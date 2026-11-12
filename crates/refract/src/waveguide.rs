//! MoQ for the waveguide runtime, over moq-tokio: a server whose sessions
//! receive a hub's broadcasts and publish theirs into it, and a client that
//! pushes a hub's broadcasts to a relay, or pulls a relay's into a hub.
//!
//! ```no_run
//! use radiant::{Hub, HubConfig};
//! use waveguide::{Shutdown, Supervisor};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let hub = Hub::new(HubConfig::default());
//! let mut runtime = Supervisor::new(Shutdown::new());
//! // Viewers and publishers on UDP 4443, with a certificate of its own...
//! let mut listen = refract::moq_tokio::listen::Config::default();
//! listen.bind = Some("[::]:4443".parse()?);
//! listen.tls.generate = vec!["localhost".into()];
//! refract::waveguide::serve(&mut runtime, listen.init(Default::default())?, &hub);
//! // ...and every broadcast goes on to a relay too.
//! let client = refract::moq_tokio::connect::Config::default().init(Default::default())?;
//! let relay = "https://relay.example.com/anon".parse()?;
//! refract::waveguide::push(&mut runtime, client, relay, &hub);
//! runtime.run().await?;
//! # Ok(())
//! # }
//! ```
//!
//! Servers and clients come from moq-tokio's configurations, which set
//! their sockets, versions, and TLS, such as a pinned certificate
//! fingerprint. Nothing here installs a logger or a crypto provider.

use std::future::Future;

use ::waveguide::{Shutdown, Supervisor};
use moq_net::origin;
use moq_tokio::RedactedUrl;
use radiant::Hub;
use url::Url;

use crate::Error;

/// Serves `hub` over MoQ through `server`: each session receives the hub's
/// broadcasts it asks for, and publishes its own into the hub as the hub's
/// publish policy allows, as with [`serve`](crate::serve) and
/// [`ingest`](crate::ingest).
///
/// Publishing is an input: it stops taking broadcasts on shutdown, ending
/// those it took. Serving is an output: it lasts until the hub closes and
/// its broadcasts have ended, then drops the server, closing its sessions.
pub fn serve(runtime: &mut Supervisor, server: moq_tokio::Server, hub: &Hub) {
    let label = match server.local_addr() {
        Ok(addr) => format!("moq server {addr}"),
        Err(_) => "moq server".to_string(),
    };
    let (arrivals, driver) = origin::Producer::new(origin::Config::default());
    let announced = arrivals.consume();
    runtime.input(
        &format!("{label} ingest"),
        move |hub, shutdown| until(shutdown, crate::ingest(announced, hub)),
        hub,
    );
    runtime.output(
        &label,
        move |hub, _| async move {
            tokio::spawn(moq_net::time::run(driver));
            let (departures, driver) = origin::Producer::new(origin::Config::default());
            tokio::spawn(moq_net::time::run(driver));
            let sessions = server.serve_both(departures.consume(), arrivals);
            tokio::select! {
                served = crate::serve(hub, departures) => served,
                stopped = sessions => stopped.map_err(Error::from),
            }
        },
        hub,
    );
}

/// Pushes every broadcast of `hub` over MoQ to the relay at `url`, through
/// `client`, which dials again whenever the session drops, as moq-tokio's
/// connections do. See [`serve`](crate::serve) for how broadcasts go out.
///
/// An output: it pushes until the hub closes and its broadcasts have
/// ended, delivers what the session still holds, and hangs up.
pub fn push(runtime: &mut Supervisor, client: moq_tokio::Client, url: Url, hub: &Hub) {
    let label = format!("moq push {}", RedactedUrl::new(&url));
    runtime.output(
        &label,
        move |hub, _| async move {
            let (departures, driver) = origin::Producer::new(origin::Config::default());
            tokio::spawn(moq_net::time::run(driver));
            let client = client.with_publisher(departures.consume());
            let connection = client.connect(url);
            let served = crate::serve(hub, departures).await;
            if let Err(error) = connection.close().await {
                log::debug!("closing the MoQ push session: {error}");
            }
            client.close().await;
            served
        },
        hub,
    );
}

/// Publishes into `hub` every broadcast the relay at `url` announces, as
/// [`ingest`](crate::ingest) does, through `client`, which dials again
/// whenever the session drops. The URL's path scopes what the relay
/// announces.
///
/// An input: it pulls until shutdown, ending the broadcasts it pulled.
pub fn pull(runtime: &mut Supervisor, client: moq_tokio::Client, url: Url, hub: &Hub) {
    let label = format!("moq pull {}", RedactedUrl::new(&url));
    runtime.input(
        &label,
        move |hub, shutdown| async move {
            let (arrivals, driver) = origin::Producer::new(origin::Config::default());
            tokio::spawn(moq_net::time::run(driver));
            let announced = arrivals.consume();
            let client = client.with_subscriber(arrivals);
            let connection = client.connect(url);
            let pulled = until(shutdown, crate::ingest(announced, hub)).await;
            drop(connection);
            client.close().await;
            pulled
        },
        hub,
    );
}

/// Runs `task` until it ends, or `shutdown` triggers.
async fn until(
    shutdown: Shutdown,
    task: impl Future<Output = Result<(), Error>>,
) -> Result<(), Error> {
    tokio::select! {
        biased;
        () = shutdown.triggered() => Ok(()),
        done = task => done,
    }
}

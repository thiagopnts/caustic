//! Inputs and outputs that are tasks of their own: the order they start and
//! stop in, and their failures.

use std::io;
use std::time::Duration;

use radiant::{Hub, HubConfig, HubEvent};
use waveguide::{RunError, Shutdown, Supervisor};

/// What a spawned run returned, within five seconds.
async fn finish(
    running: tokio::task::JoinHandle<Result<(), RunError>>,
) -> Result<(), RunError> {
    tokio::time::timeout(Duration::from_secs(5), running)
        .await
        .expect("the runtime to stop")
        .expect("the runtime not to panic")
}

#[tokio::test(flavor = "multi_thread")]
async fn task_outputs_outlast_the_inputs_they_read() {
    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    let (seen, mut started) = tokio::sync::mpsc::unbounded_channel();
    runtime.output(
        "watch",
        move |hub: Hub, _| async move {
            // Watching before any input publishes, until the hub closes.
            let mut events = hub.watch();
            let mut names = Vec::new();
            while let Some(event) = events.next().await {
                if let HubEvent::Started { name, .. } = event {
                    let _ = seen.send(name.clone());
                    names.push(name);
                }
            }
            assert_eq!(names, ["live/cam1"]);
            Ok::<_, io::Error>(())
        },
        &hub,
    );
    runtime.input(
        "publish",
        |hub: Hub, shutdown: Shutdown| async move {
            let _publisher = hub.publish("live/cam1")?;
            shutdown.triggered().await;
            Ok::<_, radiant::PublishError>(())
        },
        &hub,
    );
    let running = tokio::spawn(runtime.run());
    assert_eq!(started.recv().await.as_deref(), Some("live/cam1"));
    shutdown.trigger();
    finish(running).await.unwrap();
    assert!(hub.publish("live/cam2").is_err(), "the hub is closed");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_task_stops_the_runtime() {
    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.input(
        "doomed",
        |_, _| async { Err::<(), _>(io::Error::other("no route to the relay")) },
        &hub,
    );
    runtime.input(
        "patient",
        |_, shutdown: Shutdown| async move {
            shutdown.triggered().await;
            Ok::<_, io::Error>(())
        },
        &hub,
    );
    let error = finish(tokio::spawn(runtime.run())).await.unwrap_err();
    assert!(
        matches!(error, RunError::Input { ref input, .. } if input == "doomed"),
        "{error}"
    );
    assert!(
        error.to_string().contains("no route to the relay"),
        "{error}"
    );
    assert!(shutdown.is_triggered());

    let mut runtime = Supervisor::new(Shutdown::new());
    runtime.output(
        "doomed",
        |_, _| async { Err::<(), _>(io::Error::other("the relay hung up")) },
        &hub,
    );
    let error = finish(tokio::spawn(runtime.run())).await.unwrap_err();
    assert!(
        matches!(error, RunError::Output { ref output, .. } if output == "doomed"),
        "{error}"
    );
}

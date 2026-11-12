.DEFAULT_GOAL := check

.PHONY: check ci verify fmt fmt-check

check: fmt
	$(MAKE) verify

ci: fmt-check
	cargo build --workspace --all-targets --all-features --locked
	$(MAKE) verify

verify:
	cargo test --workspace --locked
	cargo test --workspace --no-default-features --locked
	cargo test --workspace --no-default-features --features tracing --locked
	cargo test --workspace --no-default-features --features serde --locked
	cargo test --workspace --features lumen,waveguide --locked
	cargo test --workspace --all-features --locked
	cargo test --workspace --all-features --examples --locked
	cargo clippy --workspace --all-targets --all-features --locked -- -D warnings

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all --check

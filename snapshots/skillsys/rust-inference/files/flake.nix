{
  description = "skillsys: game-agnostic skill System (Rust) with a learned model (PyTorch)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    { self, nixpkgs, rust-overlay }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      forEachSupportedSystem =
        f:
        nixpkgs.lib.genAttrs supportedSystems (
          system:
          f {
            pkgs = import nixpkgs {
              inherit system;
              overlays = [ rust-overlay.overlays.default ];
            };
          }
        );
    in
    {
      devShells = forEachSupportedSystem (
        { pkgs }:
        let
          # The crate uses edition 2024, so it needs a recent stable toolchain.
          rust = pkgs.rust-bin.stable.latest.default.override {
            extensions = [
              "rust-src"
              "rust-analyzer"
              "clippy"
              "rustfmt"
            ];
          };

          # Training only; the trained model is exported to ONNX and loaded from Rust.
          python = pkgs.python3.withPackages (
            ps: with ps; [
              torch
              numpy
              onnx
              onnxruntime
              onnxscript
              pytest
            ]
          );
        in
        {
          default = pkgs.mkShell {
            packages = [
              rust
              python
              pkgs.ruff
              pkgs.jq
            ];
            env = {
              RUST_SRC_PATH = "${rust}/lib/rustlib/src/rust/library";
            };
            # Use the tracked hooks (they require Rust and Python to be formatted).
            shellHook = ''
              if git rev-parse --git-dir >/dev/null 2>&1; then
                git config core.hooksPath .githooks
              fi
            '';
          };
        }
      );

      formatter = forEachSupportedSystem ({ pkgs }: pkgs.nixfmt);
    };
}

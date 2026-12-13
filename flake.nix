#
# flake.nix - LARQL Nix packaging
#
# Quick Start:
#   nix build                         # Build larql-cli binary
#   nix develop                       # Development shell
#   nix flake show                    # List all outputs
#
# Demo (models fetched via git-lfs, vindexes built at nix-build time):
#   nix run .#demo-list               # List available models
#   nix run .#demo                    # Walk default model (gemma4-4b)
#   nix run .#demo-<key>              # Walk a specific model
#   nix run .#demo-info               # Show GGUF metadata for local models
#   nix build .#vindex-<key>          # Build a vindex from a model
#
# OCI Containers (Linux only):
#   nix build .#container             # larql-server image
#   nix build .#container-cli         # larql CLI image
#   docker load < result
#
# See also: ./nix/README.md
#
{
  description = "LARQL - query engine for transformer model weights";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    # Supplies the exact rustc pinned in rust-toolchain.toml (nixpkgs'
    # own rustc can lag it, and the workspace's MSRV is that toolchain).
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      rust-overlay,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        nixDir = ./nix;
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        };
        lib = pkgs.lib;

        # The toolchain rust-toolchain.toml pins, so `nix build` compiles
        # with the same rustc as CI and `cargo` under rustup.
        rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
        rustPlatform = pkgs.makeRustPlatform {
          cargo = rustToolchain;
          rustc = rustToolchain;
        };

        # Import modular package definition
        larql = import (nixDir + "/package.nix") {
          inherit pkgs lib rustPlatform;
          src = self;
          commit = self.rev or self.dirtyRev or null;
        };

        # Import OCI container images (Linux only)
        containers = lib.optionalAttrs pkgs.stdenv.isLinux (
          import (nixDir + "/container.nix") { inherit pkgs lib larql; }
        );

        # Import demo (model fetch + vindex extraction + apps)
        demo = import (nixDir + "/demo.nix") { inherit pkgs lib larql; };
      in
      {
        packages = {
          default = larql;
          inherit larql;
        } // lib.optionalAttrs pkgs.stdenv.isLinux {
          container = containers.server;
          container-cli = containers.cli;
        }
        # Demo packages (model + vindex)
        // demo.packages;

        # Demo and utility apps
        apps = demo.apps;

        # Import modular development shell
        devShells.default = import (nixDir + "/shell.nix") { inherit pkgs lib larql rustToolchain; };
      }
    );
}

#
# nix/package.nix - LARQL Rust package derivation
#
# Builds the two shipped binaries, `larql` (larql-cli) and `larql-server`,
# the same pair release.yml builds. larql-python is not built here: it
# needs maturin (see the dev shell).
#
# Features:
#   Linux  - `--no-default-features`: the default `gpu` feature pulls in
#            larql-compute-metal, which only compiles on macOS.
#   Darwin - default features (`gpu` = Metal).
#   Both   - `larql-cli/research` stays on: the demo apps call
#            `larql walk`, a research verb (release.yml builds without it).
#
# Toolchain: `rustPlatform` is built by flake.nix from rust-toolchain.toml
# (via rust-overlay), so Nix compiles with the same rustc as CI.
#
{ pkgs, lib, src, rustPlatform, commit ? null }:
let
  workspace = lib.importTOML ../Cargo.toml;

  # Filter out files not needed for the build
  srcFiltered = lib.cleanSourceWith {
    inherit src;
    filter = path: type:
      let
        baseName = builtins.baseNameOf path;
        relPath = lib.removePrefix (toString src + "/") (toString path);
      in
        # Exclude nix packaging files, build artifacts, and editor config
        !(lib.hasPrefix "nix/" relPath)
        && !(lib.hasPrefix "flake" baseName)
        && !(lib.hasPrefix "result" baseName)
        && !(lib.hasPrefix "target/" relPath)
        && !(lib.hasPrefix ".git/" relPath);
  };

  # utoipa-swagger-ui's build script otherwise downloads the Swagger UI
  # zip with `curl`, which cannot work in the Nix sandbox. It accepts a
  # `file://` URL in SWAGGER_UI_DOWNLOAD_URL instead, so hand it a
  # hash-pinned copy.
  #
  # Keep this at the version utoipa-swagger-ui's build.rs defaults to
  # (SWAGGER_UI_DOWNLOAD_URL_DEFAULT): v5.32.6 for utoipa-swagger-ui
  # 10.0.2 in Cargo.lock. A crate bump that moves the default does not
  # break this build; it keeps serving this pinned UI until it is updated.
  swaggerUi = pkgs.fetchurl {
    url = "https://github.com/swagger-api/swagger-ui/archive/refs/tags/v5.32.6.zip";
    hash = "sha256-s8B+CRVZtZqDP2ZUfrH8GPKJb5bj8flT4vHvsyiqM5Q=";
  };

  cliFeatures = [ "larql-cli/research" ];
in
rustPlatform.buildRustPackage {
  pname = "larql";
  inherit (workspace.workspace.package) version;
  src = srcFiltered;

  # Vendor straight from Cargo.lock: no cargoHash to keep in step with
  # every dependency bump. Cargo.lock has no git sources, so no
  # outputHashes are needed; add them here if one appears.
  cargoLock.lockFile = ../Cargo.lock;

  nativeBuildInputs = with pkgs; [
    pkg-config
    protobuf   # protoc for tonic-build (PROTOC below)
    # protobuf-src is a `cfg(not(windows))` build-dependency of
    # larql-server and larql-router-protocol, so its build script still
    # compiles protobuf with cmake even though PROTOC makes the build
    # scripts use the nixpkgs protoc instead of the bundled one.
    cmake
  ];

  # cmake is only for protobuf-src's build script; stop its setup hook
  # from taking over configurePhase for the whole (non-cmake) workspace.
  dontUseCmakeConfigure = true;

  buildInputs = lib.optionals pkgs.stdenv.hostPlatform.isLinux [
    pkgs.openblas   # openblas-src with the `system` feature
    # openssl-sys: openblas-src's build-dependency openblas-build pulls
    # ureq with native-tls (for downloading OpenBLAS when not using the
    # system library), so it is compiled even though `system` never
    # downloads. openblas-src is a Linux/FreeBSD-only dependency.
    pkgs.openssl
  ];
  # Darwin: Accelerate, Metal and the other frameworks come from the
  # default Apple SDK in stdenv; no per-framework inputs are needed.

  # crates/larql-server/build.rs and larql-router-protocol/build.rs use
  # an explicit PROTOC when one is set.
  PROTOC = "${pkgs.protobuf}/bin/protoc";

  SWAGGER_UI_DOWNLOAD_URL = "file://${swaggerUi}";

  # `larql --version` reports the commit the build declares here
  # (crates/larql-cli/build.rs); a dirty tree reports `<rev>-dirty`.
  LARQL_BUILD_COMMIT = if commit == null then "" else commit;

  # Point openblas-src to the system library
  OPENBLAS_LIB_DIR = lib.optionalString pkgs.stdenv.hostPlatform.isLinux
    "${pkgs.openblas}/lib";

  cargoBuildFlags = [
    "-p" "larql-cli"
    "-p" "larql-server"
    "--features" (lib.concatStringsSep "," cliFeatures)
  ] ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux [
    "--no-default-features"
  ];

  # The workspace tests need model fixtures and run in the per-crate CI
  # workflows; this derivation only builds and installs the binaries.
  doCheck = false;

  meta = with lib; {
    description = "Query engine for transformer model weights — the model is the database";
    homepage = "https://github.com/chrishayuk/larql";
    license = licenses.asl20;
    mainProgram = "larql";
  };
}

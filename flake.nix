{
  description = "aivoice";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
    in {
      packages = forAll (pkgs: rec {
        aivoice = pkgs.python3Packages.buildPythonApplication {
          pname = "aivoice";
          version = "0.0.1";
          pyproject = true;
          src = ./.;
          build-system = [ pkgs.python3Packages.hatchling ];
          dependencies = with pkgs.python3Packages; [ httpx numpy ];
          nativeCheckInputs = [ pkgs.python3Packages.pytestCheckHook ];
          pythonImportsCheck = [ "aivoice" ];
          # unshare runs the model-conversion worker without network access.
          makeWrapperArgs = [ "--prefix" "PATH" ":" "${pkgs.util-linux}/bin" ];
          meta = {
            description = "Local RVC voice conversion studio for Linux: safe model management, PipeWire routing, CUDA inference, Quickshell UI.";
            license = pkgs.lib.licenses.mit;
            mainProgram = "aivoice";
          };
        };
        default = aivoice;
      });
      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            (python3.withPackages (p: with p; [ httpx numpy pytest mypy ]))
            util-linux
            ruff
          ];
        };
      });
    };
}

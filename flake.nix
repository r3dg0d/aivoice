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
          version = "0.1.0";
          pyproject = true;
          src = ./.;
          build-system = [ pkgs.python3Packages.hatchling ];
          dependencies = with pkgs.python3Packages; [ httpx numpy sherpa-onnx ];
          nativeCheckInputs = [ pkgs.python3Packages.pytestCheckHook ];
          pythonImportsCheck = [ "aivoice" ];
          # The installed launcher must be able to run background jobs (a second interpreter).
          postInstallCheck = ''
            export HOME=$(mktemp -d)
            job=$(env -u PYTHONPATH $out/bin/aivoice --json jobs submit -- tts --text Hi. -o x.wav)
            id=$(echo "$job" | ${pkgs.jq}/bin/jq -r .id)
            env -u PYTHONPATH $out/bin/aivoice --json jobs wait "$id" --timeout 60 \
              | tee /dev/stderr | ${pkgs.jq}/bin/jq -e '.result.code == "drama3"'
          '';
          # unshare runs the model-conversion worker without network access.
          makeWrapperArgs = [ "--prefix" "PATH" ":" "${pkgs.util-linux}/bin" ];
          meta = {
            description = "Local voice studio for Linux: Fish Audio Drama 3 text to speech, voice cloning, narration and an experimental live mode.";
            license = pkgs.lib.licenses.mit;
            mainProgram = "aivoice";
          };
        };
        default = aivoice;

        # Builds the voice-cloning decoder from Fish Audio's weights (needs PyTorch, CPU only).
        cloning-decoder =
          let
            llamaSrc = pkgs.fetchFromGitHub {
              owner = "ggml-org";
              repo = "llama.cpp";
              rev = "b13132";
              hash = "sha256-S0+rYDh4LGEMTVTLsvbiMc2Adh+gdlZTU33VY0YoxKw=";
            };
            py = pkgs.python3.withPackages (p: with p; [
              httpx numpy torch safetensors sentencepiece transformers pyyaml requests
            ]);
          in pkgs.writeShellScriptBin "cloning-decoder" ''
            export AIVOICE_LLAMA_SRC=${llamaSrc} PYTHONDONTWRITEBYTECODE=1
            export PYTHONPATH=${./src}
            exec ${py}/bin/python3 -m aivoice.cloning_decoder "$@"
          '';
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

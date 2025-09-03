{
  description = "julia FHS development environment";
  inputs.flake-utils.url = "github:numtide/flake-utils";

  outputs = { self, nixpkgs, flake-utils } @inputs: flake-utils.lib.eachDefaultSystem (
    system:
    let
      pkgs = nixpkgs.legacyPackages.${system};
    in
    {
      devShells = {
        default = (pkgs.buildFHSEnv {
          name = "julia-shell";
          targetPkgs =
            pkgs: (
              with pkgs; [
                julia
                pre-commit
                # from here: https://discourse.julialang.org/t/nixos-julia/128896
                # gcc13
                # libffi
                # zlib
              ]
            );
          profile = ''
            export QT_QPA_PLATFORM=wayland
          '';
          # set a custom bash prompt. requires bashrc to contain the following
          #   if [ -n "$PS1_PREFIX" ]; then
          #     export PS1="$PS1_PREFIX $PS1"
          #   fi
          runScript = ''
            bash -c 'export PS1_PREFIX="(julia)"; export QT_QPA_PLATFORM=wayland; bash -i'
          '';
        }).env;
      };
    }
  );
}

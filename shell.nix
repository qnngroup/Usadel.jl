{ stdenv, pkgs }:
(pkgs.buildFHSEnv {
  name = "julia-shell";
  targetPkgs =
    pkgs:
    (with pkgs; [ qt5.full pre-commit ]);
  profile = ''
    export QT_QPA_PLATFORM=wayland
  '';
  # set a custom bash prompt. requires bashrc to contain the following
  #   if [ -n "$PS1_PREFIX" ]; then
  #     export PS1="$PS1_PREFIX $PS1"
  #   fi
  runScript = ''
    bash -c 'export PS1_PREFIX="(julia)"; bash -i'
  '';
}).env

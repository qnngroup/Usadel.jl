# flake.nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      fhs = pkgs.buildFHSEnv {
        name = "julia-shell";
        targetPkgs = pkgs: (with pkgs; [ qt5.full ]);
        profile = "export QT_QPA_PLATFORM=wayland";
      };
    in
      {
        devShells.${system}.default = fhs.env;
      };
}

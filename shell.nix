{
  mkShell,
  nodejs_24,
  pnpm,
}:
mkShell {
  nativeBuildInputs = [ nodejs_24 ];
  buildInputs = [ pnpm ];
}

// Vite `?raw` imports a file as a string; the glossary is the single source of truth.
declare module "*.md?raw" {
  const text: string;
  export default text;
}

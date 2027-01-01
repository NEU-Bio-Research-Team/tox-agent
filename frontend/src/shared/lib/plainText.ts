/** Markdown reduced to the words a reader sees, for a one-line preview.
 *
 * The server stores a session's last message as written, so a preview of an answer
 * carried "# Heading", "**bold**" and "[1](claim:...)" literally. Emphasis is only
 * unwrapped when it is paired around a word, so an identifier such as `measured_pIC50`
 * keeps its underscore. */
export function plainText(markdown: string): string {
  return markdown
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    // a heading ends with a full stop, so the sentence after it does not run on from it
    .replace(/^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*$/gm, (_match, heading: string) => (/[.!?:;]$/.test(heading) ? heading : `${heading}.`))
    .replace(/^[ \t]{0,3}(?:>|[-*+]|\d+[.)])[ \t]+/gm, '')
    .replace(/(\*\*|__)(?=\S)(.+?)(?<=\S)\1/g, '$2')
    .replace(/(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])/g, '$1')
    .replace(/(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

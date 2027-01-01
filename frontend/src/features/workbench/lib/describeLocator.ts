/**
 * A passage locator (`table-wrap:1/row:3/cell:2`) said the way a reader would:
 * "Table 1, row 3, cell 2". An unknown shape is "excerpt", never a raw path.
 */
export function describeLocator(locator: string): string {
  const table = /table[^/:]*:(\d+)\/row:(\d+)\/cell:(\d+)/.exec(locator);
  if (table) return `Table ${table[1]}, row ${table[2]}, cell ${table[3]}`;
  const row = /table[^/:]*:(\d+)\/row:(\d+)/.exec(locator);
  if (row) return `Table ${row[1]}, row ${row[2]}`;
  return 'excerpt';
}

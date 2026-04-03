// Reusable heatmap helpers for results/scoreboard
// Usage examples:
// 1) From a list of numbers for a column:
//    const style = cellStyleFromValues(columnValues, currentValue, /*invert=*/true);
// 2) From a list of row objects with a metric key:
//    const style = cellStyleFromRows(rows, 'angle_mean', row.angle_mean, /*invert=*/true);

export type MinMax = { min: number; max: number };

/** Compute min/max from an array of numbers (ignores null/undefined/NaN). */
export function computeMinMax(values: Array<number | null | undefined>): MinMax | null {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const v of values) {
    if (typeof v === 'number' && Number.isFinite(v)) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (min === Number.POSITIVE_INFINITY || max === Number.NEGATIVE_INFINITY) return null;
  return { min, max };
}

/** Map a value to a light HSL color between red and green. */
export function heatColor(
  value: number,
  stats: MinMax,
  options?: { invert?: boolean; saturation?: number; lightness?: number }
): string | null {
  const { min, max } = stats;
  if (!Number.isFinite(min) || !Number.isFinite(max) || max === min) return null;
  const invert = options?.invert ?? true; // true => lower=green, higher=red
  const sat = options?.saturation ?? 70;
  const light = options?.lightness ?? 85;
  const t = Math.min(1, Math.max(0, (value - min) / (max - min)));
  const hue = invert ? 120 * (1 - t) : 120 * t; // 120=green, 0=red
  return `hsl(${hue}, ${sat}%, ${light}%)`;
}

/** Return an ngStyle-ready object from a column of values and the current value. */
export function cellStyleFromValues(
  columnValues: Array<number | null | undefined>,
  value: number | null | undefined,
  invert = true
): { [key: string]: string } {
  if (value === null || value === undefined || !Number.isFinite(value)) return {};
  const stats = computeMinMax(columnValues);
  if (!stats) return {};
  const bg = heatColor(value, stats, { invert });
  return bg ? { 'background-color': bg } : {};
}

/** Compute style from row objects and a numeric key. */
export function cellStyleFromRows<T extends Record<string, any>>(
  rows: T[],
  key: keyof T & string,
  value: number | null | undefined,
  invert = true
): { [key: string]: string } {
  const columnValues = rows.map(r => r?.[key] as number | null | undefined);
  return cellStyleFromValues(columnValues, value, invert);
}
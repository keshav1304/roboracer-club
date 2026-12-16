/** Decode base64 Int8 occupancy (ROS OccupancyGrid values). */
export function decodeOccB64(b64: string): Int8Array {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Int8Array(u8.buffer, u8.byteOffset, u8.byteLength);
}

/**
 * RViz-style continuous colormap into RGBA ImageData.
 * -1 unknown → cool gray; 0 free → white; 100 occupied → black.
 */
export function occupancyToImageData(
  occ: Int8Array,
  width: number,
  height: number
): ImageData {
  const img = new ImageData(width, height);
  const d = img.data;
  const n = Math.min(occ.length, width * height);
  for (let i = 0; i < n; i++) {
    const o = occ[i];
    const j = i * 4;
    if (o < 0) {
      d[j] = 168;
      d[j + 1] = 174;
      d[j + 2] = 186;
      d[j + 3] = 255;
    } else {
      const t = Math.min(100, Math.max(0, o)) / 100;
      const g = Math.round(255 * (1 - t));
      d[j] = g;
      d[j + 1] = g;
      d[j + 2] = g;
      d[j + 3] = 255;
    }
  }
  return img;
}

/** Paint occupancy onto an offscreen canvas (nearest-neighbor source). */
export function occupancyToCanvas(
  occ: Int8Array,
  width: number,
  height: number
): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d");
  if (ctx) {
    ctx.putImageData(occupancyToImageData(occ, width, height), 0, 0);
  }
  return c;
}

/** Free cells are ROS occupancy 0. Occupied and unknown both count as walls. */
function isObstacle(
  occ: Int8Array,
  width: number,
  height: number,
  col: number,
  row: number
): boolean {
  if (col < 0 || row < 0 || col >= width || row >= height) return true;
  return occ[row * width + col] !== 0;
}

/**
 * True when (col,row) in map pixels is at least `marginPx` from any
 * occupied/unknown cell (and in-bounds free).
 */
export function occupancyMeetsMargin(
  occ: Int8Array,
  width: number,
  height: number,
  col: number,
  row: number,
  marginPx: number
): boolean {
  if (!Number.isFinite(col) || !Number.isFinite(row)) return false;
  const c0 = Math.floor(col);
  const r0 = Math.floor(row);
  if (isObstacle(occ, width, height, c0, r0)) return false;
  const r = Math.max(0, marginPx);
  if (r <= 0) return true;
  const rMin = Math.max(0, Math.floor(row - r));
  const rMax = Math.min(height - 1, Math.ceil(row + r));
  const cMin = Math.max(0, Math.floor(col - r));
  const cMax = Math.min(width - 1, Math.ceil(col + r));
  const m2 = r * r;
  for (let rr = rMin; rr <= rMax; rr++) {
    for (let cc = cMin; cc <= cMax; cc++) {
      if (occ[rr * width + cc] === 0) continue;
      const dcol = cc + 0.5 - col;
      const drow = rr + 0.5 - row;
      if (dcol * dcol + drow * drow <= m2) return false;
    }
  }
  return true;
}

function nearestMarginCell(
  occ: Int8Array,
  width: number,
  height: number,
  col: number,
  row: number,
  marginPx: number
): [number, number] {
  const sc = Math.max(0, Math.min(width - 1, Math.round(col)));
  const sr = Math.max(0, Math.min(height - 1, Math.round(row)));
  if (occupancyMeetsMargin(occ, width, height, sc + 0.5, sr + 0.5, marginPx)) {
    return [sc + 0.5, sr + 0.5];
  }
  const q: number[] = [sc, sr];
  let qh = 0;
  const seen = new Uint8Array(width * height);
  seen[sr * width + sc] = 1;
  const dirs = [1, 0, -1, 0, 1];
  let visits = 0;
  while (qh < q.length && visits < 40000) {
    const c = q[qh++];
    const r = q[qh++];
    visits++;
    if (occupancyMeetsMargin(occ, width, height, c + 0.5, r + 0.5, marginPx)) {
      return [c + 0.5, r + 0.5];
    }
    for (let d = 0; d < 4; d++) {
      const nc = c + dirs[d];
      const nr = r + dirs[d + 1];
      if (nc < 0 || nr < 0 || nc >= width || nr >= height) continue;
      const k = nr * width + nc;
      if (seen[k]) continue;
      seen[k] = 1;
      q.push(nc, nr);
    }
  }
  return [col, row];
}

/**
 * Project a map-pixel point onto the set of cells with ≥ margin clearance.
 * If `fromCol`/`fromRow` are given (last valid drag sample), stay on that
 * side of the wall instead of jumping through it.
 */
export function clampOccupancyPoint(
  occ: Int8Array,
  width: number,
  height: number,
  col: number,
  row: number,
  marginPx: number,
  fromCol?: number,
  fromRow?: number
): [number, number] {
  if (marginPx < 0) marginPx = 0;
  if (occupancyMeetsMargin(occ, width, height, col, row, marginPx)) {
    return [col, row];
  }
  if (
    fromCol != null &&
    fromRow != null &&
    occupancyMeetsMargin(occ, width, height, fromCol, fromRow, marginPx)
  ) {
    let loC = fromCol;
    let loR = fromRow;
    let hiC = col;
    let hiR = row;
    for (let i = 0; i < 18; i++) {
      const midC = (loC + hiC) * 0.5;
      const midR = (loR + hiR) * 0.5;
      if (occupancyMeetsMargin(occ, width, height, midC, midR, marginPx)) {
        loC = midC;
        loR = midR;
      } else {
        hiC = midC;
        hiR = midR;
      }
    }
    return [loC, loR];
  }
  return nearestMarginCell(occ, width, height, col, row, marginPx);
}

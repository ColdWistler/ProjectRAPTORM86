//! Physical water (physical-water plan, Task 2): a bilinear depth grid mirroring
//! `TerrainGrid`, sampled by the integrator to treat the water surface
//! (`terrain_height + depth`) as a hard floor — the aircraft can no longer sink
//! below it over ocean, lakes, or rivers (the spec's "invisible seafloor" fix).

/// A uniform grid of water depths (m) over NED (north, east), bilinearly
/// sampled. Mirrors `TerrainGrid`: a mismatched length or degenerate dims fall
/// back to a safe 1×1 flat (zero-depth) grid rather than panicking, so a bad
/// config can never crash production.
pub struct WaterGrid {
    north0: f64,
    east0: f64,
    spacing: f64,
    nx: usize,
    nz: usize,
    depths: Vec<f64>,
}

impl WaterGrid {
    /// Build a grid. `depths` should be exactly `nx * nz` (row-major,
    /// `j*nx + i`); a mismatched length or degenerate dims fall back to a safe
    /// 1×1 zero-depth grid.
    pub fn new(
        north0: f64,
        east0: f64,
        spacing: f64,
        nx: usize,
        nz: usize,
        depths: Vec<f64>,
    ) -> Self {
        let spacing = if spacing > 1e-9 { spacing } else { 1.0 };
        let (nx, nz) = if nx >= 3 && nz >= 3 { (nx, nz) } else { (1, 1) };
        let depths = if depths.len() == nx * nz {
            depths
        } else {
            vec![0.0; nx * nz]
        };
        WaterGrid {
            north0,
            east0,
            spacing,
            nx,
            nz,
            depths,
        }
    }

    /// True when the grid degenerated to the safe 1×1 fallback (no real water
    /// data to sample).
    pub fn is_empty(&self) -> bool {
        self.nx <= 1 || self.nz <= 1
    }

    #[inline]
    fn cell(&self, i: usize, j: usize) -> f64 {
        self.depths[j * self.nx + i]
    }

    /// Depth (m) at an arbitrary (north, east) via bilinear interpolation over
    /// the four surrounding cells; out-of-range queries clamp to the grid edge.
    /// Mirrors `TerrainGrid::height` exactly.
    pub fn depth(&self, north: f64, east: f64) -> f64 {
        if self.nx == 0 || self.nz == 0 || self.depths.is_empty() {
            return 0.0;
        }
        if self.nx == 1 && self.nz == 1 {
            return self.depths[0];
        }
        let fx = (north - self.north0) / self.spacing.max(1e-9);
        let fz = (east - self.east0) / self.spacing.max(1e-9);
        let i = fx.floor().clamp(0.0, (self.nx as f64) - 1.0) as usize;
        let j = fz.floor().clamp(0.0, (self.nz as f64) - 1.0) as usize;
        let i1 = (i + 1).min(self.nx - 1);
        let j1 = (j + 1).min(self.nz - 1);

        let d00 = self.cell(i, j);
        let d10 = self.cell(i1, j);
        let d01 = self.cell(i, j1);
        let d11 = self.cell(i1, j1);

        let ti = (fx - i as f64).clamp(0.0, 1.0);
        let tj = (fz - j as f64).clamp(0.0, 1.0);

        let top = d00 + (d10 - d00) * ti;
        let bottom = d01 + (d11 - d01) * ti;
        top + (bottom - top) * tj
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_grid_depth_bilinear_and_clamp() {
        // 3x3 grid, spacing 10, north0=0, east0=0, depths row-major j*nx+i:
        // [[0,1,2],[3,4,5],[6,7,8]]. Cell (i,j) sits at (north=i*10, east=j*10).
        let g = WaterGrid::new(
            0.0,
            0.0,
            10.0,
            3,
            3,
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        );
        assert!((g.depth(0.0, 0.0) - 0.0).abs() < 1e-9, "corner cell (0,0)");
        assert!(
            (g.depth(10.0, 10.0) - 4.0).abs() < 1e-9,
            "centre cell (1,1) == 4"
        );
        // Bilinear quarter (5,5): fx=fz=0.5 over cells (0,0)=0,(1,0)=1,(0,1)=3,
        // (1,1)=4 -> top 0.5, bottom 3.5, lerp 2.0. (The brief's "depth(5,5)==4"
        // described the grid centre, not this point — see the ledgered ruling.)
        assert!(
            (g.depth(5.0, 5.0) - 2.0).abs() < 1e-9,
            "bilinear quarter (5,5) == 2"
        );
        assert!(
            (g.depth(-5.0, -5.0) - 0.0).abs() < 1e-9,
            "clamp to near corner"
        );
        assert!(
            (g.depth(100.0, 100.0) - 8.0).abs() < 1e-9,
            "clamp to far corner"
        );
    }

    #[test]
    fn water_grid_is_empty_and_invalid_falls_back() {
        let g = WaterGrid::new(0.0, 0.0, 10.0, 3, 3, vec![0.0; 9]);
        assert!(!g.is_empty(), "a valid 3x3 grid is not empty");
        // Degenerate dims (< 3) -> safe 1x1 fallback, reported empty.
        let small = WaterGrid::new(0.0, 0.0, 10.0, 2, 2, vec![0.0; 4]);
        assert!(small.is_empty(), "degenerate dims fall back to 1x1");
        assert!(small.depth(0.0, 0.0).abs() < 1e-9, "fallback depth is zero");
        // Mismatched depths length -> zero grid of the requested size (no panic).
        let bad = WaterGrid::new(0.0, 0.0, 10.0, 3, 3, vec![0.0; 5]);
        assert!(
            bad.depth(0.0, 0.0).abs() < 1e-9,
            "mismatched lengths give zero depth, no panic"
        );
    }
}

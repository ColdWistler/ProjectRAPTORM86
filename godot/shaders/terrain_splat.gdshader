shader_type spatial;

// Six pixel tiles. `filter_nearest` keeps the chunky retro look (no linear
// blur); `repeat_enable` tiles them across the world-space UVs.
uniform sampler2D tex_grass : filter_nearest, repeat_enable;
uniform sampler2D tex_rock : filter_nearest, repeat_enable;
uniform sampler2D tex_sand : filter_nearest, repeat_enable;
uniform sampler2D tex_snow : filter_nearest, repeat_enable;
uniform sampler2D tex_dirt : filter_nearest, repeat_enable;
uniform sampler2D tex_seabed : filter_nearest, repeat_enable;

// Tunables — adjusted at the visual smoke-test checkpoint.
uniform float tile_world_size = 16.0;     // world metres covered by one tile
uniform float rock_slope = 0.45;          // slope (1 - NORMAL.y) where rock takes over
uniform float snow_altitude = 420.0;      // world Y where snow begins
uniform float sand_altitude = 12.0;       // world Y below which sand appears
uniform float moisture_scale = 0.002;     // low-frequency moisture noise scale
uniform float water_level = 0.0;          // seabed shows below this

varying vec3 world_pos;
varying vec3 world_normal;

// Integer hash + value noise (same family as cartoon_sky.gdshader).
float hash(vec2 p) {
	uvec2 q = uvec2(ivec2(p));
	q = q * uvec2(1597334677u, 3812015801u);
	uint n = (q.x ^ q.y) * 1597334677u;
	return float(n) * (1.0 / 4294967295.0);
}
float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
	           mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	world_normal = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	vec2 uv = world_pos.xz / tile_world_size;
	float slope = 1.0 - world_normal.y;             // 0 flat -> 1 vertical
	float alt = world_pos.y;
	float moisture = noise(world_pos.xz * moisture_scale);

	// Submerged ground is seabed; dry land splats by slope/altitude/moisture.
	float under = step(alt, water_level);
	float land = 1.0 - under;
	float slope_rock = smoothstep(rock_slope, rock_slope + 0.20, slope);
	float high_snow = smoothstep(snow_altitude, snow_altitude + 120.0, alt);
	float low_sand = 1.0 - smoothstep(sand_altitude, sand_altitude + 30.0, alt);
	float rock_w = slope_rock * land;
	float snow_w = high_snow * land;
	float sand_w = low_sand * land;
	float veg_w = (1.0 - slope_rock) * (1.0 - high_snow) * (1.0 - low_sand) * land;
	float dirt_w = veg_w * (1.0 - moisture);
	float grass_w = veg_w * moisture;
	float seabed_w = under;

	float wsum = rock_w + snow_w + sand_w + dirt_w + grass_w + seabed_w + 1e-4;
	vec3 col = (texture(tex_grass, uv).rgb * grass_w
	          + texture(tex_rock, uv).rgb * rock_w
	          + texture(tex_sand, uv).rgb * sand_w
	          + texture(tex_snow, uv).rgb * snow_w
	          + texture(tex_dirt, uv).rgb * dirt_w
	          + texture(tex_seabed, uv).rgb * seabed_w) / wsum;

	ALBEDO = col;
	ROUGHNESS = 1.0;
}

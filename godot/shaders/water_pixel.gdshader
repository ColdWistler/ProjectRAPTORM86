shader_type spatial;
// Basic pixelated water for ocean/lakes (Plan 2 Task 3). Transparent, so land
// above water_level occludes it via depth test; seafloor shows through the
// alpha. Quantised world-space "pixels" + a slow scroll give the retro look.
// Foam and river ribbons are Plan 3.
render_mode blend_mix, cull_back;

uniform vec3 deep_color : source_color = vec3(0.09, 0.28, 0.42);
uniform vec3 shallow_color : source_color = vec3(0.16, 0.45, 0.55);
uniform float water_alpha : hint_range(0.0, 1.0) = 0.82;
uniform float pixel_world_size = 8.0;   // world metres per retro "pixel"
uniform float scroll_speed = 0.5;       // uv scroll per second

varying vec3 world_pos;

// Dave Hoskins' fract-based hash: stable for the coordinate ranges a flight
// sim sees (no sin() precision loss at large world coordinates).
float hash(vec2 p) {
	vec3 p3 = fract(vec3(p.xyx) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y) * p3.z);
}

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	// Quantise world XZ to a coarse, slowly-scrolling pixel grid.
	vec2 grid = floor((world_pos.xz + vec2(TIME * scroll_speed, TIME * scroll_speed * 0.6)) / pixel_world_size);
	float n = hash(grid);
	ALBEDO = mix(deep_color, shallow_color, n);
	ALPHA = water_alpha;
}

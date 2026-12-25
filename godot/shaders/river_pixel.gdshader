shader_type spatial;
// Retro pixelated river ribbon (Plan 3 Task 3). Opaque — the river bed is
// uncarved terrain, so transparency would show grass through the ribbon.
// The mesh UVs carry flow coordinates: u = arc length along the path
// (metres), v = signed metres across (-w/2 .. +w/2). The pattern scrolls
// along u => water visibly flows downstream. Foam / bed carving are later
// plans. Palette mirrors water_pixel.gdshader for a coherent world.
render_mode cull_disabled;

uniform vec3 deep_color : source_color = vec3(0.09, 0.28, 0.42);
uniform vec3 shallow_color : source_color = vec3(0.16, 0.45, 0.55);
uniform float pixel_world_size = 2.0;   // world metres per retro "pixel"
uniform float scroll_speed = 2.0;       // flow scroll per second

// Dave Hoskins' fract-based hash (same as water_pixel.gdshader — stable for
// the coordinate ranges a flight sim sees).
float hash(vec2 p) {
	vec3 p3 = fract(vec3(p.xyx) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y) * p3.z);
}

void fragment() {
	// Quantise (arc length - flow scroll, across-width metres) to the pixel
	// grid; v is signed metres, so floor() bands across the ribbon too.
	vec2 q = floor(vec2(UV.x - TIME * scroll_speed, UV.y) / pixel_world_size);
	float n = hash(q);
	ALBEDO = mix(deep_color, shallow_color, n);
}
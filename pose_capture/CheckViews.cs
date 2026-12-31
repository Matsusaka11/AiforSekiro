using System;
using System.IO;
using System.Linq;
using System.Numerics;
using SoulsFormats;

// Orthographic, double-sided depth test on bind-pose body triangles only.
// Deliberately excludes scene, equipment, alpha tests, effects and simulation.
internal static class CheckViews
{
    const int Size = 384, Scale = 128;
    static readonly float[] z = new float[Size*Size];
    static readonly int[] labels = new int[Size*Size];

    static void Draw(Vector3 a, Vector3 b, Vector3 c, int colour)
    {
        var low = Vector3.Min(a,Vector3.Min(b,c));
        var high = Vector3.Max(a,Vector3.Max(b,c));
        var u = b-a;
        var v = c-a;
        float det = u.X*v.Y-u.Y*v.X;
        if (Math.Abs(det) < 1e-6f) return;
        for (int y = Math.Max(0,(int)low.Y); y <= Math.Min(Size-1, high.Y); ++y)
            for (int x = Math.Max(0,(int)low.X); x <= Math.Min(Size-1, high.X); ++x) {
                float i = ((x-a.X)*v.Y-(y-a.Y)*v.X)/det;
                float j = (u.X*(y-a.Y)-u.Y*(x-a.X))/det;
                if (i < 0 || j < 0 || i+j > 1) continue;
                int k = y*Size+x;
                float depth = a.Z+i*u.Z+j*v.Z;
                if (depth >= z[k]) continue;
                z[k] = depth;
                labels[k] = colour;
            }
    }

    static int ID(FLVER.Vertex vertex)
    {
        var uv = vertex.UVs[0];
        int id = (int)(uv.X*4)+4*(int)(uv.Y*4);
        if (id < 0 || id > 15 || uv != Palette.UV(id)) throw new InvalidDataException("Bad colour UV");
        return id;
    }

    static void Inspect(string root, string mode, string chr, Palette palette)
    {
        var archive = BND4.Read(Path.Combine(root,mode,"chr",chr+".chrbnd.dcx"));
        var f = FLVER.Read(archive.Files.Single(x => x.Name.EndsWith(".flver")).Bytes);
        var rig = new Rig(f,palette);
        if (mode == "rig") {
            var m = f.Meshes.Last();
            for (int id = 0; id < 15; ++id) {
                var ball = m.Vertices.Where(v => ID(v) == id).ToArray();
                var centre = ball.Aggregate(Vector3.Zero,(p,v) => p+v.Positions[0])/ball.Length;
                if (ball.Length != 86 || Vector3.Distance(centre,rig.Centres[id]) > 1e-5 ||
                    ball.Any(v => f.Bones[m.BoneIndices[v.BoneIndices[0]]].Name != palette.Bones[id]))
                    throw new InvalidDataException("Marker offset or bone mismatch: "+palette.Bones[id]);
            }
        }
        foreach (int angle in new[] {0,45,90,135,180,225,270,315}) {
            for (int i = 0; i < z.Length; i++) { z[i] = float.MaxValue; labels[i] = -1; }
            var rotation = Matrix4x4.CreateRotationY((float)(angle*Math.PI/180));
            for (int mi = 0; mi < f.Meshes.Count; ++mi) {
                if (chr == "c7100" ? (mi > 0 && mi < 7) : ((mi > 9 && mi < 18) || mi == 27)) continue;
                var m = f.Meshes[mi];
                var pts = m.Vertices.Select(v => Vector3.Transform(v.Positions[0],rotation)*Scale
                    + new Vector3(Size/2,32,0)).ToArray();
                var faces = m.FaceSets.Single(s => (uint)s.Flags == 0).Vertices;
                for (int j = 0; j < faces.Length; j += 3) {
                    int a = (int)faces[j], b = (int)faces[j+1], c = (int)faces[j+2], id = -1;
                    if (a == b || a == c || b == c) continue;
                    if (mi >= 28) {
                        id = ID(m.Vertices[a]);
                        if (id != ID(m.Vertices[b]) || id != ID(m.Vertices[c]))
                            throw new InvalidDataException("Texture interpolation across marker boundary.");
                    }
                    Draw(pts[a],pts[b],pts[c],id);
                }
            }
            int[] pixels = new int[15];
            foreach (int id in labels) if (id >= 0 && id < 15) ++pixels[id];
            Console.WriteLine("{0},{1},{2},{3},{4}",chr,mode,angle,pixels.Count(n => n >= 20),string.Join(",",pixels));
        }
    }

    internal static void Run(string root, string csv)
    {
        var palette = new Palette(csv);
        Console.WriteLine("model,mode,yaw,visible_20px," + string.Join(",",palette.Bones));
        foreach (string chr in new[] {"c7100","c7110"})
            foreach (string mode in new[] {"package","rig"}) Inspect(root,mode,chr,palette);
    }
}

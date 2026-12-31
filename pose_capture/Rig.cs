using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using SoulsFormats;

internal class Rig
{
    readonly int[] joints;
    internal readonly Vector3[] Centres;
    static readonly int[,] Links = { {0,1},{1,2},{1,3},{3,4},{4,5},{1,6},{6,7},{7,8},
                                     {2,9},{9,10},{10,11},{2,12},{12,13},{13,14} };

    static Matrix4x4 Transform(FLVER f, int id)
    {
        if (id < 0) return Matrix4x4.Identity;
        var b = f.Bones[id];
        var r = b.Rotation;
        return Matrix4x4.CreateScale(b.Scale) * Matrix4x4.CreateRotationX(r.X) *
               Matrix4x4.CreateRotationZ(r.Z) * Matrix4x4.CreateRotationY(r.Y) *
               Matrix4x4.CreateTranslation(b.Translation) * Transform(f,b.ParentIndex);
    }

    internal Rig(FLVER f, Palette t)
    {
        joints = t.Bones.Select(name => f.Bones.IndexOf(f.Bones.Single(b => b.Name == name))).ToArray();
        Centres = joints.Select(id => Transform(f,id).Translation).ToArray();
        if (Centres[0].Y < 1.8 || Centres[5].X < .65 || Centres[8].X > -.65 || Centres[11].Y > .15)
            throw new InvalidDataException("Unknown reference pose.");
    }

    // The surface version chooses an elliptical area around each joint in
    // bind space. Do not paint the separately simulated cloth meshes.
    static readonly Vector3[] Radius = {
        new Vector3(.115f,.090f,.21f), new Vector3(.132f,.11f,.30f), new Vector3(.094f,.108f,.35f),
        new Vector3(.113f,.124f,.24f), new Vector3(.105f,.109f,.23f), new Vector3(.083f,.088f,.18f),
        new Vector3(.113f,.124f,.24f), new Vector3(.105f,.109f,.23f), new Vector3(.083f,.088f,.18f),
        new Vector3(.101f,.105f,.285f),new Vector3(.122f,.098f,.29f),new Vector3(.100f,.073f,.17f),
        new Vector3(.101f,.105f,.285f),new Vector3(.122f,.098f,.29f),new Vector3(.100f,.073f,.17f)
    };
    int Classify(Vector3 p)
    {
        float best = 1;
        int result = -1;
        for (int i = 0; i < Centres.Length; ++i) {
            float d = ((p-Centres[i])/Radius[i]).LengthSquared();
            if (d < best) { best = d; result = i; }
        }
        return result;
    }

    internal Streams.Added Paint(FLVER f, int index, int mat, int[] totals)
    {
        var orig = f.Meshes[index];
        var a = new Streams.Added(f,index,mat);
        var mapping = new Dictionary<int,uint>();
        foreach (var set in orig.FaceSets) {
            var marks = new List<uint>();
            var main = new List<uint>();
            var v = set.Vertices;
            for (int i = 0; i < v.Length; i += 3) {
                var p = Vector3.Zero;
                for (int j = 0; j < 3; ++j) p += orig.Vertices[(int)v[i+j]].Positions[0];
                int id = Classify(p/3);
                if (id < 0) {
                    for (int j = 0; j < 3; ++j) main.Add(v[i+j]);
                    continue;
                }
                if ((uint)set.Flags == 0) ++totals[id];
                for (int j = 0; j < 3; ++j) {
                    int vertex = (int)v[i+j], key = vertex*16 + id;
                    uint next;
                    if (!mapping.TryGetValue(key,out next)) {
                        next = a.Add(orig,vertex,id,-1,orig.Vertices[vertex].Positions[0]);
                        mapping.Add(key,next);
                    }
                    marks.Add(next);
                }
            }
            if (main.Count + marks.Count != v.Length) throw new InvalidDataException("Triangle loss.");
            set.Vertices = main.ToArray();
            a.AddSet(set,marks.ToArray(),set.CullBackfaces);
        }
        return a.Rows.Count == 0 ? null : a;
    }

    internal Streams.Added Skeleton(FLVER f, int source, int mat)
    {
        var orig = f.Meshes[source];
        var a = new Streams.Added(f,source,mat);
        var local = joints.Select(j => orig.BoneIndices.IndexOf(j)).ToArray();
        if (local.Any(i => i < 0 || i > 255)) throw new InvalidDataException("Missing joint in skin palette.");
        a.Mesh.BoundingBoxMin = f.Header.BoundingBoxMin;
        a.Mesh.BoundingBoxMax = f.Header.BoundingBoxMax;
        var faces = new List<uint>();
        int sides = 12, bands = 8;
        for (int id = 0; id < 15; ++id) {
            float radius = id == 0 ? .073f : (id == 2 ? .052f : .060f);
            uint top = a.Add(orig,0,id,local[id],Centres[id]+Vector3.UnitY*radius);
            for (int y = 1; y < bands; ++y) {
                double theta = y*Math.PI/bands;
                for (int x = 0; x < sides; ++x) {
                    double phi = 2*x*Math.PI/sides;
                    var v = new Vector3((float)(Math.Cos(phi)*Math.Sin(theta)),(float)Math.Cos(theta),
                                        (float)(Math.Sin(phi)*Math.Sin(theta)));
                    a.Add(orig,0,id,local[id],Centres[id]+v*radius);
                }
            }
            uint bottom = a.Add(orig,0,id,local[id],Centres[id]-Vector3.UnitY*radius);
            for (int j = 0; j < sides; ++j) {
                uint p = top+1+(uint)j, q = top+1+(uint)((j+1)%sides);
                faces.AddRange(new[] {top,q,p});
                for (int k = 1; k < bands-1; ++k) {
                    uint u = p+(uint)sides, v = q+(uint)sides;
                    faces.AddRange(new[] {p,q,u,u,q,v});
                    p=u; q=v;
                }
                faces.AddRange(new[] {bottom,p,q});
            }
        }
        // A short tube joins each pair. Its two rings follow their respective
        // joints. The endpoints are hidden inside the rigid marker spheres.
        for (int edge = 0; edge < Links.GetLength(0); ++edge) {
            int i = Links[edge,0], j = Links[edge,1];
            var axis = Vector3.Normalize(Centres[j]-Centres[i]);
            var u = Vector3.Normalize(Vector3.Cross(axis,Vector3.UnitZ));
            var v = Vector3.Cross(axis,u);
            uint start = (uint)a.Rows.Count;
            for (int k = 0; k < 8; ++k) {
                double t = k*Math.PI/4;
                var d = .013f*((float)Math.Cos(t)*u+(float)Math.Sin(t)*v);
                a.Add(orig,0,15,local[i],Centres[i]+d);
                a.Add(orig,0,15,local[j],Centres[j]+d);
                uint p = start+(uint)(2*k), q = start+(uint)((2*k+2)%16);
                faces.AddRange(new[] {p,q,p+1,q,q+1,p+1});
            }
        }
        foreach (var s in orig.FaceSets) a.AddSet(s,faces.ToArray(),false);
        return a;
    }
}

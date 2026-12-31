using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Collections.Generic;
using SoulsFormats;

// Read-only check of the final DCX files. BYTE4C must be inspected as unsigned
// bytes; SoulsFormats 2019 decodes these weights as signed bytes / 127.
internal static class CheckCharacters
{
    static readonly string[] Joints = ("Head Spine2 Pelvis " +
        "L_UpperArm L_Forearm L_Hand L_Thigh L_Calf L_Foot " +
        "R_UpperArm R_Forearm R_Hand R_Thigh R_Calf R_Foot").Split(' ');
    static void Check(bool ok, string reason)
    {
        if (!ok) throw new InvalidDataException(reason);
    }
    class Model
    {
        public byte[] Data;
        public FLVER F;
        public Model(string root, string chr)
        {
            string path = Path.Combine(root, "chr", chr + ".chrbnd.dcx");
            Data = BND4.Read(path).Files.Single(x => x.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase)).Bytes;
            F = FLVER.Read(Data);
            Check(!F.Header.BigEndian && F.Header.Version == 0x2001A, "Unexpected FLVER version");
        }
        int I(int p) { return BitConverter.ToInt32(Data, p); }
        public void CheckBones(Model source)
        {
            Check(F.Bones.Count == source.F.Bones.Count, "Bone count changed");
            for (int i = 0; i < F.Bones.Count; i++)
            {
                var a = source.F.Bones[i];
                var b = F.Bones[i];
                Check(a.Name == b.Name && a.ParentIndex == b.ParentIndex && a.ChildIndex == b.ChildIndex &&
                    a.PreviousSiblingIndex == b.PreviousSiblingIndex && a.NextSiblingIndex == b.NextSiblingIndex &&
                    a.Translation.Equals(b.Translation) && a.Rotation.Equals(b.Rotation) && a.Scale.Equals(b.Scale) &&
                    a.BoundingBoxMin.Equals(b.BoundingBoxMin) && a.BoundingBoxMax.Equals(b.BoundingBoxMax) &&
                    a.Unk3C == b.Unk3C, "Bone changed: " + i + " " + a.Name);
            }
        }

        // Index the vertex-buffer table through this mesh's actual buffer pointer.
        public Vertex[] ReadSkin(int mesh)
        {
            var m = F.Meshes[mesh];
            int mt = 128 + F.Dummies.Count * 64 + F.Materials.Count * 32 + F.Bones.Count * 128;
            int vt = mt + F.Meshes.Count * 48 + I(0x50) * 32;
            int row = mt + mesh * 48;
            int buffer = I(I(row + 44));
            Check(m.Dynamic && I(row + 40) == 1 && buffer >= 0 && buffer < I(0x24), "Invalid buffer");
            int entry = vt + buffer * 32;
            int layout = I(entry + 4), stride = I(entry + 8), count = I(entry + 12);
            int start = checked(I(0x0c) + I(entry + 28));
            var format = F.BufferLayouts[layout];
            var ids = format.Single(x => x.Semantic.ToString() == "BoneIndices");
            var weights = format.Single(x => x.Semantic.ToString() == "BoneWeights");
            Check(m.VertexBuffers.Single().LayoutIndex == layout && count == m.Vertices.Count && count > 0 &&
                stride == format.Size && I(entry + 24) == checked(stride * count) &&
                start >= I(0x0c) && checked(start + stride * count) <= Data.Length, "Buffer shape");
            Check(ids.Type.ToString() == "Byte4B" && weights.Type.ToString() == "Byte4C" &&
                weights.StructOffset == ids.StructOffset + 4, "Unsupported skin format");
            if (layout == 7) Check(stride == 48 && ids.StructOffset == 20, "Bad layout 7");
            var result = new Vertex[count];
            for (int v = 0; v < count; ++v)
            {
                int p = start + stride * v;
                int b = p + ids.StructOffset;
                var pos = new Vector3(BitConverter.ToSingle(Data, p), BitConverter.ToSingle(Data, p + 4),
                    BitConverter.ToSingle(Data, p + 8));
                Check(pos.Equals(m.Vertices[v].Positions[0]) && pos.LengthSquared() < 10000f,
                    "Invalid or inconsistent position");
                for (int k = 0; k < 4; ++k)
                {
                    int local = Data[b + k];
                    Check(m.Vertices[v].BoneIndices[k] == local, "Index decoding mismatch");
                    if (Data[b + 4 + k] == 0) continue;
                    Check(local < m.BoneIndices.Count && m.BoneIndices[local] >= 0 &&
                        m.BoneIndices[local] < F.Bones.Count, "Invalid local/global bone mapping");
                }
                result[v] = new Vertex { Position = pos, Indices = I(b), Weights = I(b + 4) };
            }
            return result;
        }
    }

    struct Vertex
    {
        public Vector3 Position;
        public int Indices, Weights;
        public override int GetHashCode() { return Position.GetHashCode() ^ Indices ^ Weights; }
    }
    static bool SurfaceLayout(FLVER.Mesh mesh)
    {
        if (mesh.VertexBuffers.Count != 1) return false;
        int layout = mesh.VertexBuffers[0].LayoutIndex;
        return layout == 7 || layout == 8 || layout == 10;
    }
    static int Validate(Model original, Model target, bool rig, Dictionary<int, HashSet<Vertex>> sources)
    {
        target.CheckBones(original);
        int baseCount = original.F.Meshes.Count, extra = target.F.Meshes.Count - baseCount;
        Check(rig ? extra == 1 : extra > 0, "Unexpected number of appended meshes: " + extra);
        int vertices = 0, triangles = 0;
        for (int i = baseCount; i < target.F.Meshes.Count; i++)
        {
            var m = target.F.Meshes[i];
            Check(SurfaceLayout(m), "Unexpected appended layout");
            var vs = target.ReadSkin(i);
            vertices += vs.Length;
            var used = new HashSet<int>();
            foreach (var set in m.FaceSets)
            {
                Check(!set.TriangleStrip && set.Vertices.Length % 3 == 0, "Expected triangle list");
                for (int j = 0; j < set.Vertices.Length; j += 3)
                {
                    int a = (int)set.Vertices[j], b = (int)set.Vertices[j+1], c = (int)set.Vertices[j+2];
                    Check((uint)a < vs.Length && (uint)b < vs.Length && (uint)c < vs.Length, "Triangle index out of range");
                    if (Vector3.Cross(vs[b].Position - vs[a].Position, vs[c].Position - vs[a].Position).LengthSquared() <= 0)
                        continue;
                    used.Add(a); used.Add(b); used.Add(c);
                    triangles++;
                }
            }
            Check(used.Count > 0, "No drawable triangles on mesh " + i);
            if (rig)
            {
                Check(m.VertexBuffers.Single().LayoutIndex == 7, "Rig missing layout 7");
                var visible = new HashSet<string>();
                for (int j = 0; j < vs.Length; ++j)
                {
                    Check(vs[j].Weights == 255, "Rig weight must be [255,0,0,0] at vertex " + j);
                    int global = m.BoneIndices[vs[j].Indices & 255];
                    string bone = target.F.Bones[global].Name;
                    Check(Joints.Contains(bone), "Unexpected rig bone " + global + " " + bone);
                    if (used.Contains(j)) visible.Add(bone);
                }
                Check(visible.SetEquals(Joints), "Missing rig bones: " + string.Join(", ", Joints.Except(visible)));
                Console.WriteLine("    weighted joints: " + string.Join(", ", visible.OrderBy(x => x)));
            }
            else
            {
                bool matched = sources.Any(x => {
                    var source = original.F.Meshes[x.Key];
                    return source.VertexBuffers.Single().LayoutIndex == m.VertexBuffers.Single().LayoutIndex &&
                        source.BoneIndices.SequenceEqual(m.BoneIndices) && vs.All(v => x.Value.Contains(v));
                });
                Check(matched, "Surface mesh " + i + " differs from source position, weights, indices or bone table");
            }
        }
        Console.WriteLine("    PASS bones={0} extraMeshes={1} vertices={2} drawableTrianglesAcrossPasses={3}",
            target.F.Bones.Count, extra, vertices, triangles);
        return vertices;
    }
    static int Main(string[] args)
    {
        try
        {
            foreach (string chr in new[] {"c7100", "c7110"})
            {
                var source = new Model(args[0], chr);
                var index = new Dictionary<int, HashSet<Vertex>>();
                for (int i = 0; i < source.F.Meshes.Count; ++i)
                    if (SurfaceLayout(source.F.Meshes[i])) index[i] = new HashSet<Vertex>(source.ReadSkin(i));
                Console.WriteLine("{0} original bones={1} meshes={2} eligible={3}", chr, source.F.Bones.Count,
                    source.F.Meshes.Count, index.Count);

                foreach (var mode in new[] { "package", "rig" })
                {
                    Console.WriteLine("  " + mode);
                    var output = new Model(Path.Combine(args[1], mode), chr);
                    Validate(source, output, mode == "rig", index);
                }
            }
            return 0;
        }
        catch (Exception err) { Console.Error.WriteLine(err); return 1; }
    }
}


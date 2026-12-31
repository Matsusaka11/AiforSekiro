using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using SoulsFormats;

// The Yabber build of SoulsFormats decodes some unsigned attributes as signed.
// Keep the source vertex bytes verbatim. For new vertices change only the
// intended fields, then validate their decoded positions and UVs on readback.
internal static class Streams
{
    internal sealed class Added
    {
        public int Source;
        public FLVER.Mesh Mesh;
        public List<int> Rows = new List<int>(), IDs = new List<int>(), Bones = new List<int>();

        public Added(FLVER f, int source, int material)
        {
            var m = f.Meshes[source];
            Source = source;
            Mesh = new FLVER.Mesh {
                Dynamic = m.Dynamic, MaterialIndex = material, DefaultBoneIndex = m.DefaultBoneIndex,
                BoneIndices = m.BoneIndices.ToList(), Vertices = new List<FLVER.Vertex>(),
                BoundingBoxMin = m.BoundingBoxMin, BoundingBoxMax = m.BoundingBoxMax,
                BoundingBoxUnk = m.BoundingBoxUnk, Unk1 = m.Unk1, FaceSets = new List<FLVER.FaceSet>(),
                VertexBuffers = m.VertexBuffers.Select(b =>
                    new FLVER.VertexBuffer(b.BufferIndex,b.LayoutIndex,b.VertexSize)).ToList()
            };
        }

        public uint Add(FLVER.Mesh source, int row, int id, int bone, Vector3 position)
        {
            uint index = (uint)Rows.Count;
            if (index >= 65535) throw new InvalidDataException("16-bit vertex limit.");
            var v = new FLVER.Vertex(source.Vertices[row]);
            v.Positions[0] = position;
            v.UVs[0] = Palette.UV(id);
            Mesh.Vertices.Add(v);
            Rows.Add(row);
            IDs.Add(id);
            Bones.Add(bone);
            return index;
        }

        public void AddSet(FLVER.FaceSet s, uint[] indices, bool cull)
        {
            if (s.IndexSize != 16 || s.TriangleStrip || indices.Length % 3 != 0)
                throw new InvalidDataException("Unrecognized face layout.");
            Mesh.FaceSets.Add(new FLVER.FaceSet(s.Flags,false,cull,s.Unk06,s.Unk07,s.IndexSize,indices));
        }
    }

    static int Word(byte[] b, int p) { return BitConverter.ToInt32(b,p); }
    static void Check(bool ok) { if (!ok) throw new InvalidDataException("Unexpected FLVER vertex stream."); }

    struct Block
    {
        public int At, Count, Size, Layout;
        public Block(byte[] b, int meshId, int bufferId)
        {
            int meshes = 128 + 64*Word(b,20) + 32*Word(b,24) + 128*Word(b,28);
            int buffers = meshes + 48*Word(b,32) + 32*Word(b,80);
            int mesh = meshes + 48*meshId;
            Check(bufferId < Word(b,mesh+40));
            int buf = buffers + 32*Word(b,Word(b,mesh+44) + 4*bufferId);
            Layout = Word(b,buf+4);
            Size = Word(b,buf+8);
            Count = Word(b,buf+12);
            At = Word(b,12) + Word(b,buf+28);
            Check(checked(Count*Size) == Word(b,buf+24) && At >= 0 && checked(At+Count*Size) <= b.Length);
        }
    }

    internal static byte[] Encode(byte[] original, FLVER f, List<Added> additions)
    {
        int first = f.Meshes.Count;
        f.Meshes.AddRange(additions.Select(a => a.Mesh));
        byte[] result = f.Write();
        for (int i = 0; i < first; ++i) {
            for (int j = 0; j < f.Meshes[i].VertexBuffers.Count; ++j) {
                var from = new Block(original,i,j);
                var to = new Block(result,i,j);
                Check(from.Layout == to.Layout && from.Size == to.Size && from.Count == to.Count);
                Buffer.BlockCopy(original,from.At,result,to.At,from.Count*from.Size);
            }
        }
        for (int n = 0; n < additions.Count; ++n) {
            var a = additions[n];
            var from = new Block(original,a.Source,0);
            var to = new Block(result,first+n,0);
            Check(a.Mesh.VertexBuffers.Count == 1 && from.Size == to.Size && from.Layout == to.Layout &&
                  to.Count == a.Rows.Count && (to.Layout == 7 || to.Layout == 8 || to.Layout == 10));
            var layout = f.BufferLayouts[to.Layout];
            int uv = layout.First(x => x.Semantic.ToString() == "UV").StructOffset;
            int colour = layout.Single(x => x.Semantic.ToString() == "VertexColor").StructOffset;
            int indices = layout.Single(x => x.Semantic.ToString() == "BoneIndices").StructOffset;
            int weights = layout.Single(x => x.Semantic.ToString() == "BoneWeights").StructOffset;
            Check(uv == colour+4 && colour == weights+4 && weights == indices+4 && uv+8 <= to.Size);
            for (int k = 0; k < to.Count; ++k) {
                int src = from.At + from.Size*a.Rows[k], dst = to.At + to.Size*k;
                Check(a.Rows[k] < from.Count);
                if (a.Bones[k] < 0) {
                    // Preserve the source skinning, normals and tangents.
                    Buffer.BlockCopy(original,src,result,dst,colour);
                    Buffer.BlockCopy(original,src+uv+4,result,dst+uv+4,to.Size-uv-4);
                } else {
                    // Keep the new position. One rigid attachment with UNORM8 weight 1.
                    Buffer.BlockCopy(original,src+12,result,dst+12,indices-12);
                    Array.Clear(result,dst+indices,8);
                    result[dst+indices] = checked((byte)a.Bones[k]);
                    result[dst+weights] = 255;
                }
                for (int j = 0; j < 4; ++j) result[dst+colour+j] = 255;
            }
        }
        var saved = FLVER.Read(result);
        Check(saved.Meshes.Count == f.Meshes.Count && saved.Bones.Count == f.Bones.Count);
        for (int i = 0; i < additions.Count; ++i) {
            var a = additions[i];
            var m = saved.Meshes[first+i];
            Check(m.Vertices.Count == a.Rows.Count && m.BoneIndices.SequenceEqual(a.Mesh.BoneIndices));
            for (int k = 0; k < m.Vertices.Count; ++k) {
                var v = m.Vertices[k];
                Check(v.UVs[0] == Palette.UV(a.IDs[k]) && v.Positions[0] == a.Mesh.Vertices[k].Positions[0]);
                if (a.Bones[k] >= 0) Check(v.BoneIndices[0] == a.Bones[k]);
            }
        }
        return result;
    }
}

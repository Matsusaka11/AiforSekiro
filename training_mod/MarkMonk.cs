// Extend the blade-only marker to the full shaft or just the blade side of the grip.
// .NET Framework 4.x, Yabber 1.3.1 SoulsFormats.dll, reviewed Sekiro 1.06 archives.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using SoulsFormats;

class MarkMonk {
    static void Check(bool ok, string message) {
        if (!ok) throw new InvalidDataException(message);
    }

    static bool Purple(FLVER.Material m) {
        return Path.GetFileName(m.MTD) == "M[A]_NoLight.mtd" &&
            m.Textures.Any(t => t.Type == "g_DiffuseTexture" &&
                Path.GetFileName(t.Path) == "SYSTEX_EnemyWeaponPurple_a.tif");
    }

    static int Triangles(FLVER.Mesh mesh) {
        return mesh.FaceSets.Single(s => (uint)s.Flags == 0).GetFaces().Count;
    }

    // The two Sekiro 1.06 models share bind-space axes. Dummy 12 lies on the
    // grip collar, not necessarily at the moving hand or a hitbox boundary.
    static float Grip(FLVER f, int bone) {
        var grip = f.Dummies.Single(d => d.AttachBoneIndex == bone && d.ReferenceID == 12);
        Check(Math.Abs(grip.Position.Z + .963332f) < .0001f, "Unexpected grip");
        return grip.Position.Z;
    }

    static bool Front(FLVER.Mesh mesh, uint[] face, float grip) {
        // Keep triangles straddling the collar unpainted, including coarse LODs.
        return face.All(v => mesh.Vertices[(int)v].Positions[0].Z <= grip);
    }

    static byte[] MarkFront(byte[] original, FLVER f, int shaft, int wrap, int purple, float grip) {
        var sources = Enumerable.Range(0, f.Meshes.Count).ToList();
        foreach (int i in new[] { shaft, wrap }) {
            var mesh = f.Meshes[i];
            var back = Build.CopyMesh(mesh);
            var front = Build.CopyMesh(mesh);
            front.MaterialIndex = purple;
            foreach (var set in mesh.FaceSets) {
                var on = new List<uint>();
                var off = new List<uint>();
                foreach (var face in set.GetFaces())
                    (Front(mesh, face, grip) ? on : off).AddRange(face);
                Check(on.Count > 0 && off.Count > 0, "Empty grip partition");
                back.FaceSets.Add(Build.Faces(set, off));
                front.FaceSets.Add(Build.Faces(set, on));
            }
            f.Meshes[i] = back;
            f.Meshes.Add(front);
            sources.Add(i);
        }
        var bytes = f.Write();
        Build.RestoreStreams(original, bytes, sources);
        return bytes;
    }

    static void VerifyFront(FLVER source, FLVER result, int shaft, int wrap, int blade, float grip) {
        int count = source.Meshes.Count;
        Check(result.Meshes.Count == count + 2 && result.Materials.Count == source.Materials.Count,
            "Unexpected front marker draws");
        for (int i = 0; i < result.Meshes.Count; i++) {
            int index = i < count ? i : (i == count ? shaft : wrap);
            var old = source.Meshes[index];
            var mesh = result.Meshes[i];
            bool marked = i >= count || i == blade;
            Check(mesh.MaterialIndex == (marked ? source.Meshes[blade].MaterialIndex : old.MaterialIndex)
                && Purple(result.Materials[mesh.MaterialIndex]) == marked, "Unexpected front material");
            Check(mesh.FaceSets.Count == old.FaceSets.Count, "Missing LOD");
            for (int j = 0; j < old.FaceSets.Count; j++) {
                var set = mesh.FaceSets[j];
                var expected = old.FaceSets[j].GetFaces().AsEnumerable();
                if (index == shaft || index == wrap)
                    expected = expected.Where(face => Front(old, face, grip) == marked);
                Check(set.Flags == old.FaceSets[j].Flags && set.GetFaces().SelectMany(t => t)
                    .SequenceEqual(expected.SelectMany(t => t)), "Changed triangle or wrong side of grip");
                if (marked) Check(set.GetFaces().All(t => Front(mesh, t, grip)), "Purple behind grip");
            }
        }
    }

    static void WriteModel(string source, string id, int shaft, int wrap, int blade, bool frontOnly) {
        string name = id + ".chrbnd.dcx";
        var chr = BND4.Read(Path.Combine(source, name));
        var entry = chr.Files.Single(e => e.Name.EndsWith(".flver"));
        var original = entry.Bytes;
        var f = FLVER.Read(original);
        var weapon = new[] { shaft, wrap, blade };
        int bone = f.Bones.FindIndex(b => b.Name == "Naginata");
        var tip = f.Meshes[blade];
        int purple = tip.MaterialIndex;
        Check(bone >= 0 && Purple(f.Materials[purple]) && Triangles(tip) == 584, "Unknown blade");
        Check(Triangles(f.Meshes[shaft]) == 1226 && Triangles(f.Meshes[wrap]) == 4128, "Unknown handle");
        foreach (int i in weapon) {
            var m = f.Meshes[i];
            // The phantom also has a belt mesh called c5005_rope. Never select by name alone.
            Check(m.BoneIndices[bone] == bone && m.Vertices.All(v => v.BoneIndices[0] == bone &&
                v.BoneWeights[0] != 0 && v.BoneWeights.Skip(1).All(w => w == 0)), "Non-weapon vertices");
            Check(m.VertexBuffers.Select(b => b.LayoutIndex).SequenceEqual(
                tip.VertexBuffers.Select(b => b.LayoutIndex)), "Incompatible vertex layout");
            Check(m.FaceSets.Count == 6 && m.FaceSets.Select(s => s.Flags).SequenceEqual(
                tip.FaceSets.Select(s => s.Flags)), "Unexpected LODs");
        }

        if (frontOnly) {
            entry.Bytes = MarkFront(original, f, shaft, wrap, purple, Grip(f, bone));
        } else {
            // The full control only changes two material indices.
            var data = (byte[])original.Clone();
            int table = checked(128 + 64 * BitConverter.ToInt32(data, 20) +
                32 * BitConverter.ToInt32(data, 24) + 128 * BitConverter.ToInt32(data, 28));
            foreach (int i in new[] { shaft, wrap }) {
                int offset = checked(table + i * 48 + 4);
                int old = f.Meshes[i].MaterialIndex;
                Check(old != purple && BitConverter.ToInt32(data, offset) == old, "Unexpected material slot");
                Buffer.BlockCopy(BitConverter.GetBytes(purple), 0, data, offset, 4);
            }
            entry.Bytes = data;
        }
        string target = Path.GetFullPath(name);
        Check(!File.Exists(target), "Use an empty output directory");
        chr.Write(target);
        var saved = BND4.Read(target);
        Check(saved.Files.Count == chr.Files.Count && saved.Files.Zip(chr.Files, (a, b) =>
            a.ID == b.ID && a.Name == b.Name && a.Flags == b.Flags && a.Bytes.SequenceEqual(b.Bytes)
        ).All(ok => ok), "Archive round trip");
        var result = FLVER.Read(saved.Files.Single(e => e.Name.EndsWith(".flver")).Bytes);
        if (frontOnly) {
            VerifyFront(FLVER.Read(original), result, shaft, wrap, blade, Grip(result, bone));
            Console.WriteLine("{0}: blade and front grip, {1} marked triangles at LOD0.", id,
                result.Meshes.Where(m => m.MaterialIndex == purple).Sum(m => Triangles(m)));
            return;
        }
        Check(result.Meshes.Count == f.Meshes.Count && result.Materials.Count == f.Materials.Count,
            "Unexpected draw count");
        for (int i = 0; i < result.Meshes.Count; i++) {
            int material = result.Meshes[i].MaterialIndex;
            Check(material == (weapon.Contains(i) ? purple : f.Meshes[i].MaterialIndex) &&
                Purple(result.Materials[material]) == weapon.Contains(i), "Unexpected marker coverage");
        }
        Console.WriteLine("{0}: blade, shaft and wrap, {1} marked triangles at LOD0.", id,
            weapon.Sum(i => Triangles(result.Meshes[i])));
    }

    internal static void MarkBoth(string source, bool front) {
        MarkOne(source, "c5005", front);
        MarkOne(source, "c5000", front);
    }

    internal static void MarkOne(string source, string id, bool front) {
        if (id == "c5005") WriteModel(source, id, 17, 18, 22, front);
        else if (id == "c5000") WriteModel(source, id, 24, 26, 36, front);
        else throw new ArgumentException("Unknown Monk model.");
    }

    static int Main(string[] args) {
        try {
            bool front = args.Length == 2 && args[1] == "--front-only";
            if (!front && args.Length != 1) throw new ArgumentException("MarkMonk <chr> [--front-only]");
            MarkBoth(args[0], front);
            return 0;
        } catch (Exception e) {
            Console.Error.WriteLine(e.GetType().Name + ": " + e.Message);
            return 1;
        }
    }
}

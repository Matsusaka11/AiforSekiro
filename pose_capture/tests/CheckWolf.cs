using System;
using System.Linq;
using System.IO;
using SoulsFormats;

class CheckWolf
{
    static void Check(bool pass, string reason)
    {
        if (!pass) throw new Exception(reason);
    }
    static void Main(string[] args)
    {
        string input = args[0], output = args[1];
        var files = Directory.GetFiles(Path.Combine(output, "parts"));
        Check(files.Length == 16, "file count");
        long meshes = 0, faces = 0, indices = 0, entries = 0, totalBytes = 0;
        foreach(string file in files)
        {
            var source = BND4.Read(Path.Combine(input, "parts", Path.GetFileName(file)));
            var twin = Path.Combine(args[2], "parts", Path.GetFileName(file));
            Check(File.ReadAllBytes(twin).SequenceEqual(File.ReadAllBytes(file)), "Mismatched Wolf files");
            var target = BND4.Read(file);
            Check(target.Compression == DCX.Type.SekiroDFLT, "compression");
            Check(source.Files.Count == target.Files.Count, "members");
            totalBytes += new FileInfo(file).Length;
            for(int i = 0; i < source.Files.Count; ++i)
            {
                var a = source.Files[i];
                var b = target.Files[i];
                Check(a.ID == b.ID && a.Name == b.Name && a.Flags == b.Flags, "member metadata");
                if (!a.Name.ToLowerInvariant().EndsWith(".flver"))
                {
                    Check(a.Bytes.SequenceEqual(b.Bytes), "unmodified entries");
                    entries++;
                    continue;
                }
                Check(a.Bytes.Length == b.Bytes.Length, "FLVER length");
                var original = FLVER.Read(a.Bytes);
                var actual = FLVER.Read(b.Bytes);
                long removed = 0;
                foreach(var m in original.Meshes)
                {
                    meshes++;
                    foreach(var f in m.FaceSets)
                    {
                        faces++;
                        indices += f.Vertices.Length;
                        foreach(var idx in f.Vertices)
                        {
                            if ((idx & 0xff) != 0) removed++;
                            if (idx > 255) removed++;
                        }
                        Array.Clear(f.Vertices, 0, f.Vertices.Length);
                    }
                }
                Check(removed > 0, "no original triangles");
                for (int k = 0; k < a.Bytes.Length; k++)
                {
                    if (a.Bytes[k] == b.Bytes[k]) continue;
                    Check(b.Bytes[k] == 0, "unexpected change");
                    removed--;
                }
                Check(removed == 0, "extra changes");
                Check(actual.Meshes.SelectMany(m => m.FaceSets).All(f => f.Vertices.All(v => v == 0)), "triangle");
                Check(original.Write().SequenceEqual(actual.Write()), "normalized FLVER");
                Console.WriteLine("Verified " + b.Name.Split('\\').Last());
            }
        }
        Console.WriteLine("meshes={0} facesets={1} indices={2} triangles={3} unmodified_members={4} bytes={5}", meshes, faces, indices, indices/3, entries, totalBytes);
    }
}


// Reconstruct Wolf's fire-marked outfit in a fresh local build directory.
using System;
using System.IO;
using System.Linq;
using System.Reflection;
using SoulsFormats;

static class BuildShura
{
    static void Main(string[] args)
    {
        // Reuse the checked patch without changing the original package's part list.
        var method = typeof(HideWolf).GetMethod("Hide", BindingFlags.Static | BindingFlags.NonPublic);
        var hide = (Action<byte[]>)Delegate.CreateDelegate(typeof(Action<byte[]>), method);
        using (var index = File.OpenRead(args[0]))
        using (var data = File.OpenRead(args[1]))
        {
            // Same local archive lookup as .build/weapon-tools/Extract.cs.
            var archive = BHD5.Read(index, BHD5.Game.DarkSouls3);
            foreach (var name in args.Skip(2))
            {
                if (Path.GetFileName(name) != name || !name.EndsWith(".partsbnd.dcx"))
                    throw new InvalidDataException(name);
                uint hash = 0;
                foreach (char c in "/parts/" + name) hash = unchecked(hash * 37 + c);
                var entry = archive.Buckets.SelectMany(b => b).Single(e => e.FileNameHash == hash);
                var part = BND4.Read(entry.ReadFile(data));
                var model = part.Files.Single(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase));
                if (!String.Equals(Path.GetFileName(model.Name), name.Replace(".partsbnd.dcx", ".flver"),
                                   StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("Unexpected model in " + name);
                hide(model.Bytes);
                var bytes = part.Write(DCX.Type.SekiroDFLT);

                var check = BND4.Read(bytes);
                if (part.Files.Count != check.Files.Count)
                    throw new InvalidDataException("Member count changed in " + name);
                for (int i = 0; i < part.Files.Count; ++i)
                {
                    var before = part.Files[i];
                    var after = check.Files[i];
                    if (before.ID != after.ID || before.Name != after.Name || before.Flags != after.Flags
                        || !before.Bytes.SequenceEqual(after.Bytes))
                        throw new InvalidDataException("Member changed while packing " + name);
                }
                var mesh = FLVER.Read(check.Files.Single(f => f.Name == model.Name).Bytes);
                var sets = mesh.Meshes.SelectMany(m => m.FaceSets).ToList();
                if (sets.Count == 0 || sets.Any(f => f.Vertices.Any(v => v != 0)))
                    throw new InvalidDataException("Unexpected geometry in " + name);
                Console.WriteLine("{0}: verified {1} face sets", name, sets.Count);
                using (var output = new FileStream(name, FileMode.CreateNew, FileAccess.Write))
                    output.Write(bytes, 0, bytes.Length);
            }
        }
    }
}

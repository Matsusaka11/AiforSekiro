using System;
using System.IO;
using System.Linq;
using SoulsFormats;

public static class HideWolf
{
    // Wolf's face, shinobi clothing, arm and leg variants. No equipment archives.
    private static readonly string[] Parts = {
        "fc_m_0200", "bd_m_9000", "bd_m_9030", "bd_m_9040",
        "am_m_9000", "am_m_9010", "lg_m_9000", "lg_m_9050"
    };

    public static void Build(string originals, string package)
    {
        Build(originals, package, false);
    }

    internal static void Build(string originals, string package, bool includeShura)
    {
        Build(originals, package, includeShura, null);
    }

    internal static void Build(string originals, string package, bool includeShura, string[] selected)
    {
        string source = Path.Combine(originals, "parts");
        string output = Path.Combine(Path.GetFullPath(package), "parts");
        for (var dir = Directory.GetParent(output); dir != null; dir = dir.Parent)
            if (File.Exists(Path.Combine(dir.FullName, "sekiro.exe")))
                throw new IOException("Choose a staging directory outside the game.");
        if (Directory.Exists(output))
            throw new IOException("Refusing to reuse " + output);

        var outfits = includeShura
            ? Parts.Concat(new[] { "bd_m_9110", "am_m_9110", "lg_m_9110", "hd_m_9110", "fc_m_0240" })
            : Parts;
        var names = from part in outfits from suffix in new[] { "", "_l" } select part + suffix;
        if (selected != null)
        {
            if (selected.Length == 0 || selected.Except(names).Any() || selected.Distinct().Count() != selected.Length)
                throw new InvalidDataException("Unexpected Wolf parts.");
            names = selected;
        }
        foreach (string name in names)
        {
            string path = Path.Combine(source, name + ".partsbnd.dcx");
            if (!File.Exists(path)) throw new FileNotFoundException("Missing Wolf part", path);
        }

        Directory.CreateDirectory(output);
        foreach (string name in names)
        {
            string filename = name + ".partsbnd.dcx";
            var binder = BND4.Read(Path.Combine(source, filename));
            var model = binder.Files.Single(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase));
            if (!String.Equals(Path.GetFileName(model.Name), name + ".flver", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Unexpected model in " + filename);
            Hide(model.Bytes);
            byte[] bytes = binder.Write(DCX.Type.SekiroDFLT);
            using (var file = new FileStream(Path.Combine(output, filename), FileMode.CreateNew, FileAccess.Write))
                file.Write(bytes, 0, bytes.Length);
        }
    }

    private static void Hide(byte[] data)
    {
        // This SoulsFormats version changes the layout on FLVER.Write(). Patch only
        // the verified index ranges so bones, vertices and cloth bindings stay intact.
        var model = FLVER.Read(data);
        var sets = model.Meshes.SelectMany(m => m.FaceSets).ToArray();
        if (model.Header.BigEndian || model.Header.Version != 0x2001A ||
            sets.Length == 0 || sets.Length != BitConverter.ToInt32(data, 0x50))
            throw new InvalidDataException("Unsupported Wolf FLVER header.");

        checked
        {
            // The face set table follows the header, dummies, materials, bones and meshes.
            int row = 0x80 + model.Dummies.Count * 0x40 + model.Materials.Count * 0x20
                + model.Bones.Count * 0x80 + model.Meshes.Count * 0x30;
            int payload = BitConverter.ToInt32(data, 0x0C);
            if (payload < row + sets.Length * 0x20)
                throw new InvalidDataException("Invalid FLVER data offset.");
            foreach (var set in sets)
            {
                int count = BitConverter.ToInt32(data, row + 8);
                int start = payload + BitConverter.ToInt32(data, row + 12);
                int size = BitConverter.ToInt32(data, row + 16);
                if (set.TriangleStrip || set.IndexSize != 16 || count != set.Vertices.Length ||
                    count % 3 != 0 || size != count * 2 || start < payload || start + size > data.Length)
                    throw new InvalidDataException("Unsupported Wolf triangle list.");
                for (int i = 0; i < count; i++)
                    if (BitConverter.ToUInt16(data, start + i * 2) != set.Vertices[i])
                        throw new InvalidDataException("FLVER index table mismatch.");
                // All three corners point at vertex 0. This also covers LOD and shadow passes.
                Array.Clear(data, start, size);
                row += 0x20;
            }
        }
    }
}

using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;
using SoulsFormats;

// One constant UV per triangle samples the middle of a 4 x 4 colour chart.
// All levels through 16 x 16 have perfectly uniform BC1 tiles.
public class Palette
{
    const string Name = "SYSTEX_PoseCapture_a";
    public readonly string[] Bones;
    readonly ushort[] colours;

    public Palette(string csv)
    {
        var entries = File.ReadAllLines(csv, Encoding.UTF8).Skip(1).Select(l => l.Split(',')).ToArray();
        if (entries.Length != 16 || entries.Where((e,i) => int.Parse(e[0]) != i).Any() || entries[15][1] != "Link")
            throw new InvalidDataException("Expected 15 joints and Link in markers.csv.");
        Bones = entries.Take(15).Select(e => e[1]).ToArray();
        colours = entries.Select(e => Pack565(Convert.ToInt32(e[3].Substring(1),16))).ToArray();
        if (colours.Distinct().Count() != 16) throw new InvalidDataException("Duplicate palette entry.");
    }

    static ushort Pack565(int rgb)
    {
        return (ushort)(((rgb >> 8) & 0xF800) | ((rgb >> 5) & 0x07E0) | ((rgb >> 3) & 31));
    }

    public static Vector3 UV(int id)
    {
        return new Vector3(((id % 4) + .5f) / 4, ((id / 4) + .5f) / 4, 0);
    }

    byte[] Atlas()
    {
        var stream = new MemoryStream();
        using (var w = new BinaryWriter(stream)) {
            w.Write(Encoding.ASCII.GetBytes("DDS "));
            foreach (int n in new int[] { 124, 0xA1007, 128, 128, 8192, 0, 8, 0,0,0,0,0,0,0,0,0,0,0,
                                            32, 4, 0x31545844, 0,0,0,0,0, 0x401008, 0,0,0,0 })
                w.Write(n);
            if (stream.Position != 128) throw new InvalidDataException("Invalid DDS header.");
            for (int side = 128; side > 0; side /= 2) {
                int n = Math.Max(1, side / 4);
                for (int y = 0; y < n; ++y)
                    for (int x = 0; x < n; ++x) {
                        w.Write(colours[n < 4 ? 15 : (y * 4 / n) * 4 + x * 4 / n]);
                        w.Write((ushort)0);
                        w.Write(0);
                    }
            }
        }
        return stream.ToArray();
    }

    public void Save(string originals, string package)
    {
        string rel = @"other\systex.tpf.dcx";
        var tpf = TPF.Read(Path.Combine(originals,rel));
        var bytes = Atlas();
        foreach (string n in new[] { Name, Name + "_l" }) {
            if (tpf.Textures.Any(x => x.Name == n)) throw new InvalidDataException("Already patched.");
            tpf.Textures.Add(new TPF.Texture(n,0,0,0,bytes));
        }
        string dest = Path.Combine(package,rel);
        Directory.CreateDirectory(Path.GetDirectoryName(dest));
        tpf.Write(dest, DCX.Type.SekiroDFLT);
        var saved = TPF.Read(dest);
        if (tpf.Textures.Count != saved.Textures.Count || !tpf.Textures.Zip(saved.Textures,
            (a,b) => a.Name == b.Name && a.Bytes.SequenceEqual(b.Bytes)).All(v => v))
            throw new InvalidDataException("Texture verification failed.");
    }

    public static FLVER.Material Material(FLVER.Material original, FLVER.Material template)
    {
        var m = new FLVER.Material("PoseCapture", template.MTD, original.Flags, template.GXBytes);
        m.Unk18 = original.Unk18;
        var t = template.Textures.Single(tex => tex.Type == "g_DiffuseTexture");
        m.Textures.Add(new FLVER.Texture(t.Type, @"N:\NTC\data\other\SysTex\" + Name + ".tif",
            t.ScaleX, t.ScaleY, t.Unk10, t.Unk11, t.Unk14, t.Unk18, t.Unk1C));
        return m;
    }
}

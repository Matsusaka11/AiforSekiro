using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using SoulsFormats;

internal class Build
{
    static void Character(string src, string dest, string name, string expected, Palette palette,
                          FLVER.Material template, bool skeleton)
    {
        string file = Path.Combine("chr",name+".chrbnd.dcx");
        var bytes = File.ReadAllBytes(Path.Combine(src,file));
        using (var hash = SHA256.Create())
            if (!BitConverter.ToString(hash.ComputeHash(bytes)).Replace("-","").Equals(expected))
                throw new InvalidDataException("Unexpected source version for "+name);
        var binder = BND4.Read(bytes);
        var model = binder.Files.Single(e => e.Name.EndsWith(".flver"));
        var f = FLVER.Read(model.Bytes);
        int body = f.Meshes.FindIndex(m => f.Materials[m.MaterialIndex].Name == "c7100_BodyMaterial");
        if (f.Meshes.Count != 28 || body != (name == "c7100" ? 8 : 6))
            throw new InvalidDataException("Unsupported character mesh table.");

        int mat = f.Materials.Count;
        f.Materials.Add(Palette.Material(f.Materials[f.Meshes[body].MaterialIndex],template));
        var rig = new Rig(f,palette);
        var additions = new List<Streams.Added>();
        if (skeleton) {
            // Hide skin, hair and clothes. Keep all other original attachments.
            for (int i = 0; i < f.Meshes.Count; i++) {
                bool hide = name == "c7100" ? (i == 0 || i >= 7) : (i <= 9 || (i >= 18 && i <= 26));
                if (hide) foreach (var s in f.Meshes[i].FaceSets) Array.Clear(s.Vertices,0,s.Vertices.Length);
            }
            additions.Add(rig.Skeleton(f,body,mat));
        } else {
            // Large simulated cloth sheets occlude the elbows and knees, even
            // in the reference pose. Leave their simulation inputs in place.
            int[] covers = name == "c7100" ? new[] {17,18,27} : new[] {24,25};
            foreach (int cover in covers)
                foreach (var s in f.Meshes[cover].FaceSets) Array.Clear(s.Vertices,0,s.Vertices.Length);
            int[] paint = name == "c7100" ? new[] {7,8,14,15,16,19,20,21,23,25,26}
                                          : new[] {5,6,19,20,21};
            int[] totals = new int[15];
            foreach (var index in paint) {
                var a = rig.Paint(f,index,mat,totals);
                if (a != null) additions.Add(a);
            }
            Console.WriteLine("{0} surface triangles by marker: {1}",name,string.Join(",",totals));
            if (totals.Any(n => n == 0)) throw new InvalidDataException("Missing surface marker.");
        }
        model.Bytes = Streams.Encode(model.Bytes,f,additions);
        var outFile = Path.Combine(dest,file);
        Directory.CreateDirectory(Path.GetDirectoryName(outFile));
        binder.Write(outFile,DCX.Type.SekiroDFLT);
        var saved = BND4.Read(outFile);
        if (saved.Files.Count != binder.Files.Count || !saved.Files.Zip(binder.Files,
            (a,b) => a.ID == b.ID && a.Name == b.Name && a.Flags == b.Flags && a.Bytes.SequenceEqual(b.Bytes)).All(v => v))
            throw new InvalidDataException("Character binder verification failed.");
        Console.WriteLine("{0} {1} / {2} added meshes, {3} added vertices",name,
            skeleton ? "rig" : "surface",additions.Count,additions.Sum(a => a.Rows.Count));
    }

    static void Main(string[] args)
    {
        if (args.Length == 3 && args[0] == "--check-views") {
            CheckViews.Run(args[1],args[2]);
            return;
        }
        if (args.Length != 3) throw new ArgumentException("Build.exe originals markers.csv empty-output-root");
        var root = new DirectoryInfo(Path.GetFullPath(args[2]));
        for (var d = root; d != null; d = d.Parent)
            if (File.Exists(Path.Combine(d.FullName,"sekiro.exe")))
                throw new IOException("Do not build inside the game.");
        if (root.Exists && root.EnumerateFileSystemInfos().Any()) throw new IOException("Choose a new empty folder.");
        var palette = new Palette(args[1]);
        var reference = BND4.Read(Path.Combine(args[0],@"chr\c9001.chrbnd.dcx"));
        var template = FLVER.Read(reference.Files.Single(e => e.Name.EndsWith(".flver")).Bytes)
            .Materials.Single(m => m.MTD.EndsWith("M[A]_NoLight.mtd",StringComparison.OrdinalIgnoreCase));
        foreach (bool skeleton in new[] {false,true}) {
            string dest = Path.Combine(root.FullName,skeleton ? "rig" : "package");
            Character(args[0],dest,"c7100","6D927A0F93968A7D6BADC4939A0EAC4CC8E56E8C10991E57EE3E0834AD34A283",palette,template,skeleton);
            Character(args[0],dest,"c7110","943917512B8E66D600806F028E6F2A79E57945D5CE69E8392C2B698D182128FA",palette,template,skeleton);
            palette.Save(args[0],dest);
        }
        HideWolf.Build(args[0],Path.Combine(root.FullName,"package"));
        string other = Path.Combine(root.FullName,"rig","parts");
        Directory.CreateDirectory(other);
        foreach (var f in Directory.GetFiles(Path.Combine(root.FullName,"package","parts")))
            File.Copy(f,Path.Combine(other,Path.GetFileName(f)));
        Console.WriteLine("Wrote and verified both character packages in "+root.FullName);
    }
}

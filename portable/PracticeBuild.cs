// Build only from individual local assets in an isolated work directory.
// The Python caller checks the pinned inputs and every finished package.
using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using SoulsFormats;

static class PracticeBuild
{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr LoadLibraryEx(string path, IntPtr file, uint flags);

    static int Main(string[] args)
    {
        try {
            if (args.Length < 3 || !Path.IsPathRooted(args[0]) ||
                !String.Equals(Path.GetFileName(args[0]), "oo2core_6_win64.dll",
                               StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Expected a verified game codec.");
            // Use only the exact game library verified by the caller and system dependencies.
            if (LoadLibraryEx(args[0], IntPtr.Zero, 0x00000800) == IntPtr.Zero)
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
            switch (args[1]) {
                case "purple":
                case "purple-only":
                    if (args.Length != 7) throw new ArgumentException("purple");
                    Build.Run(new[] {args[2],args[3],args[4],args[5],args[6]}, args[1] == "purple");
                    break;
                case "front":
                    if (args.Length < 4) throw new ArgumentException("front");
                    foreach (var id in args.Skip(3)) MarkMonk.MarkOne(args[2], id, true);
                    break;
                case "wolf":
                    if (args.Length < 5) throw new ArgumentException("wolf");
                    HideWolf.Build(args[2], args[3], true, args.Skip(4).ToArray());
                    break;
                case "events":
                    for (int i=2; i<args.Length; ++i) {
                        var name = Path.GetFileName(args[i]);
                        if (!name.EndsWith(".emevd.dcx", StringComparison.OrdinalIgnoreCase))
                            throw new ArgumentException("Expected a map event file.");
                        byte[] raw = DCX.Decompress(args[i]);
                        using (var dst = new FileStream(Path.GetFileNameWithoutExtension(name),
                                                        FileMode.CreateNew, FileAccess.Write))
                            dst.Write(raw, 0, raw.Length);
                    }
                    break;
                default: throw new ArgumentException("Unexpected build step.");
            }
            return 0;
        } catch (Exception err) {
            Console.Error.WriteLine(err.GetType().Name + ": " + err.Message);
            return 1;
        }
    }
}

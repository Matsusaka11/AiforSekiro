// Yabber 1.3.1 SoulsFormats.dll, .NET Framework 4.x
using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Security.Cryptography;
using System.Collections.Generic;
using SoulsFormats;

class Build {
    const string TextureName = "SYSTEX_EnemyWeaponPurple_a";
    const string TexturePath = @"N:\NTC\data\other\SysTex\" + TextureName + ".tif";
    static void Check(bool ok, string why) { if(!ok) throw new InvalidDataException(why); }
    static int I32(byte[] data,int p) { return BitConverter.ToInt32(data,p); }

    // SoulsFormats re-encodes packed normals, skin weights and UVs when writing.
    // Copy all vertex streams verbatim, including the extra draw of a split mesh.
    internal static void RestoreStreams(byte[] original, byte[] result, List<int> sources) {
        int oldMesh=MeshTable(original), newMesh=MeshTable(result);
        int oldBuffer=BufferTable(original,oldMesh), newBuffer=BufferTable(result,newMesh);
        for(int i=0;i<sources.Count;i++) {
            int a=oldMesh+48*sources[i], b=newMesh+48*i;
            int count=I32(original,a+40);
            Check(count==I32(result,b+40),"Vertex buffer count");
            for(int j=0;j<count;j++) {
                int src=oldBuffer+32*I32(original,I32(original,a+44)+4*j);
                int dst=newBuffer+32*I32(result,I32(result,b+44)+4*j);
                int size=checked(I32(original,src+8)*I32(original,src+12));
                Check(I32(original,src+4)==I32(result,dst+4) && I32(result,dst+8)==I32(original,src+8) &&
                    I32(result,dst+12)==I32(original,src+12) && size==I32(original,src+24) && size==I32(result,dst+24),"Vertex layout");
                Buffer.BlockCopy(original,I32(original,12)+I32(original,src+28),result,I32(result,12)+I32(result,dst+28),size);
            }
        }
    }
    static int MeshTable(byte[] b) { return 128+64*I32(b,20)+32*I32(b,24)+128*I32(b,28); }
    static int BufferTable(byte[] b,int meshes) { return meshes+48*I32(b,32)+32*I32(b,80); }

    internal static FLVER.Mesh CopyMesh(FLVER.Mesh m) {
        return new FLVER.Mesh { Dynamic=m.Dynamic,MaterialIndex=m.MaterialIndex,DefaultBoneIndex=m.DefaultBoneIndex,
            BoneIndices=m.BoneIndices,Vertices=m.Vertices,BoundingBoxMin=m.BoundingBoxMin,BoundingBoxMax=m.BoundingBoxMax,
            BoundingBoxUnk=m.BoundingBoxUnk,Unk1=m.Unk1,FaceSets=new List<FLVER.FaceSet>(),
            VertexBuffers=m.VertexBuffers.Select(b=>new FLVER.VertexBuffer(b.BufferIndex,b.LayoutIndex,b.VertexSize)).ToList() };
    }
    internal static FLVER.FaceSet Faces(FLVER.FaceSet original,List<uint> faces) {
        return new FLVER.FaceSet(original.Flags,false,original.CullBackfaces,original.Unk06,original.Unk07,original.IndexSize,faces.ToArray());
    }
    static FLVER.Material Purple(FLVER.Material orig, FLVER.Material template) {
        // Preserve the model-mask prefix in Name for draws switched by animations.
        var mat=new FLVER.Material(orig.Name,template.MTD,orig.Flags,template.GXBytes);
        mat.Unk18=orig.Unk18;
        var t=template.Textures.Single(v=>v.Type=="g_DiffuseTexture");
        mat.Textures.Add(new FLVER.Texture(t.Type,TexturePath,t.ScaleX,t.ScaleY,t.Unk10,t.Unk11,t.Unk14,t.Unk18,t.Unk1C));
        return mat;
    }
    static bool Selected(uint v,byte[] bits) { return (bits[v>>3] & (1<<(int)(v&7)))!=0; }
    static byte[] Edit(byte[] raw,IEnumerable<string[]> rows,FLVER.Material template,List<string> report) {
        var f=FLVER.Read(raw);
        var sources=Enumerable.Range(0,f.Meshes.Count).ToList();
        foreach(var r in rows) {
            int index=int.Parse(r[2]),material=int.Parse(r[3]);
            var mesh=f.Meshes[index]; var old=f.Materials[material];
            Check(mesh.MaterialIndex==material && mesh.Vertices.Count==int.Parse(r[4]),"Unexpected model "+r[0]);
            var bits=Convert.FromBase64String(r[5]);
            Check(bits.Length==(mesh.Vertices.Count+7)/8,"Selection bitmap size");
            var normal=CopyMesh(mesh); var purple=CopyMesh(mesh);
            int totalPurple=0,totalNormal=0,basePurple=0,baseNormal=0;
            foreach(var fs in mesh.FaceSets) {
                var on=new List<uint>(); var off=new List<uint>();
                foreach(var face in fs.GetFaces()) {
                    var dest=face.All(v=>Selected(v,bits))?on:off;
                    dest.AddRange(face);
                }
                purple.FaceSets.Add(Faces(fs,on)); normal.FaceSets.Add(Faces(fs,off));
                totalPurple+=on.Count; totalNormal+=off.Count;
                if((uint)fs.Flags==0) {basePurple+=on.Count/3;baseNormal+=off.Count/3;}
            }
            Check(totalPurple>0 && basePurple>0,"Empty reviewed surface: "+r[0]+"/"+index);
            purple.MaterialIndex=f.Materials.Count;
            f.Materials.Add(Purple(old,template));
            if(totalNormal==0) {
                mesh.MaterialIndex=purple.MaterialIndex;
            } else {
                f.Meshes[index]=normal;
                f.Meshes.Add(purple);
                sources.Add(index);
            }
            report.Add(string.Join("\t",r[0],index,old.Name,Path.GetFileNameWithoutExtension(old.MTD),basePurple,baseNormal));
        }
        var bytes=f.Write();
        RestoreStreams(raw,bytes,sources);
        var read=FLVER.Read(bytes);
        Check(read.Meshes.Count==sources.Count && read.Materials.Count==f.Materials.Count && read.Bones.Count==f.Bones.Count,"FLVER round trip");
        return bytes;
    }
    static FLVER ReadModel(string path) {
        return FLVER.Read(BND4.Read(path).Files.Single(e=>e.Name.EndsWith(".flver")).Bytes);
    }
    internal static void Run(string[] args) {
        Run(args, true);
    }
    internal static void Run(string[] args, bool texture) {
        if(args.Length!=5) throw new ArgumentException("Build originals solid.dds held-surfaces.txt new-package coverage.txt");
        string src=args[0],dst=args[3];
        Check(!Directory.Exists(dst) || !Directory.EnumerateFileSystemEntries(dst).Any(),"Use an empty output directory");
        Directory.CreateDirectory(Path.Combine(dst,"chr")); Directory.CreateDirectory(Path.Combine(dst,"other"));
        var rows=File.ReadAllLines(args[2]);
        var template=rows.Length == 0 ? null : ReadModel(Path.Combine(src,@"chr\c9001.chrbnd.dcx")).Materials.Single(m=>m.MTD.EndsWith("M[A]_NoLight.mtd",StringComparison.OrdinalIgnoreCase));
        var report=new List<string>(); int models=0;
        foreach(var group in rows.Select(l=>l.Split('\t')).GroupBy(r=>r[0])) {
            string name=group.Key+".chrbnd.dcx";
            string path=Path.Combine(src,"chr",name);
            byte[] file=File.ReadAllBytes(path);
            using(var hash=SHA256.Create()) Check(BitConverter.ToString(hash.ComputeHash(file)).Replace("-","").ToLowerInvariant()==group.First()[1],"Original archive version: "+name);
            var chr=BND4.Read(file);
            var entry=chr.Files.Single(e=>e.Name.EndsWith(".flver"));
            entry.Bytes=Edit(entry.Bytes,group,template,report);
            string target=Path.Combine(dst,"chr",name);
            chr.Write(target);
            var saved=BND4.Read(target);
            Check(saved.Files.Count==chr.Files.Count && saved.Files.Zip(chr.Files,(a,b)=>a.ID==b.ID && a.Name==b.Name && a.Flags==b.Flags && a.Bytes.SequenceEqual(b.Bytes)).All(v=>v),"Binder round trip: "+name);
            models++;
        }
        if(texture) {
            const string sys=@"other\systex.tpf.dcx";
            var tpf=TPF.Read(Path.Combine(src,sys));
            var dds=File.ReadAllBytes(args[1]);
            foreach(string name in new[]{TextureName,TextureName+"_l"}) tpf.Textures.Add(new TPF.Texture(name,0,0,0,dds));
            tpf.Write(Path.Combine(dst,sys));
            Check(TPF.Read(Path.Combine(dst,sys)).Textures.Skip(tpf.Textures.Count-2).All(t=>t.Bytes.SequenceEqual(dds)),"DDS round trip");
        }
        File.WriteAllLines(args[4],report,new UTF8Encoding(true));
        Console.WriteLine("{0} character models, {1} reviewed draws",models,report.Count);
    }
    static void Main(string[] args) {
        try { Run(args); } catch(Exception e) { Console.Error.WriteLine(e.Message+"\n"+e.StackTrace); Environment.ExitCode=1; }
    }
}

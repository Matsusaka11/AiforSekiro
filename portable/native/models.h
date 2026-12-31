// Transform the specific PC 1.06 character meshes and the system texture table.
// All storage is temporary. Only a successfully validated result is committed.
namespace r3 {
inline uint16_t u16(const Bytes& b,size_t p) {
    range(b.size(),p,2);
    uint16_t v; memcpy(&v,b.data()+p,2); return v;
}
inline float real(const Bytes& b,size_t p) {
    range(b.size(),p,4);
    float v; memcpy(&v,b.data()+p,4); return v;
}
inline std::wstring wide(const Bytes& b,size_t p) {
    std::wstring s;
    for (size_t i=0;i<1024;++i) {
        auto c=u16(b,p+2*i);
        if (!c) return s;
        s.push_back(c);
    }
    throw Invalid{};
}
inline size_t append(Bytes& b,const Bytes& v) {
    size_t k=b.size(); b.insert(b.end(),v.begin(),v.end()); return k;
}
inline size_t string_at(Bytes& b,const std::wstring& text) {
    auto k=b.size();
    auto p=reinterpret_cast<const unsigned char*>(text.c_str());
    b.insert(b.end(),p,p+(text.size()+1)*2);
    return k;
}
inline void align16(Bytes& b) { b.resize((b.size()+15)&~size_t(15)); }

inline void texture(Bytes& b) {
    const auto count=u32(b,8);
    check(count==26 && u32(b,12)==0x10300);
    auto out=slice(b,0,16+20*count);
    out.resize(out.size()+40);
    put(out,8,count+2);
    std::vector<Bytes> images;
    for (size_t i=0;i<count;++i) {
        const size_t k=16+20*i;
        put(out,k+12,string_at(out,wide(b,u32(b,k+12))));
        images.push_back(slice(b,u32(b,k),u32(b,k+4)));
    }
    for (auto suffix:{L"",L"_l"}) {
        size_t k=16+20*images.size();
        put(out,k+12,string_at(out,std::wstring(L"SYSTEX_EnemyWeaponPurple_a")+suffix));
        put(out,k+8,5u<<16);
        images.emplace_back(purple_dds,purple_dds+sizeof(purple_dds)-1);
    }
    const size_t payload=out.size();
    std::map<Bytes,size_t> seen;
    for (size_t i=0;i<images.size();++i) {
        const auto& image=images[i];
        const size_t k=16+20*i;
        if (!seen.count(image)) seen.emplace(image,append(out,image));
        put(out,k,seen.at(image));
        put(out,k+4,image.size());
    }
    check(out.size()<=b.size());
    out.resize(b.size());
    put(out,4,out.size()-payload);
    b.swap(out);
}

struct Target {
    size_t offset=0,size=0;
    int index=-1;
    bool part=false;
    std::string name;
    explicit operator bool() const { return index>=0; }
};
inline Target identify(const unsigned char* p,size_t n) {
    // Do not copy unselected game data. Only read the BND4 entry table and
    // match exact FLVER filenames. Animations, physics and cloth are untouched.
    auto get=[&](size_t k) { range(n,k,4); uint32_t v;memcpy(&v,p+k,4);return v; };
    if (n<100 || get(16)!=64 || get(32)!=36 || get(12)>64 || get(48)!=0x47401) return {};
    for (size_t j=0;j<get(12);++j) {
        size_t k=64+36*j;
        size_t name=get(k+32);
        if (name>=get(40) || get(40)>n || name%2) return {};
        std::string s;
        for (;name+2<=get(40);name+=2) {
            if (!p[name] && !p[name+1]) break;
            unsigned c=p[name];
            if (p[name+1] || c=='/' || c=='\\') s.clear();
            else s+=char((c>='A' && c<='Z') ? c+32 : c);
        }
        if (s.size()<=6 || s.substr(s.size()-6)!=".flver") continue;
        s.resize(s.size()-6);
        Target t{get(k+24),get(k+8),-1,false,s};
        if (get(k+12) || get(k+20) || t.size!=get(k+16) || t.size<128 ||
            t.offset<get(40) || t.offset>n || t.size>n-t.offset) return {};
        for (unsigned i=0;i<std::size(wolf);++i)
            if (s==wolf[i].name) { t.index=i;t.part=true;return t; }
        for (unsigned i=0;i<std::size(character);++i)
            if (s==character[i].name) { t.index=i;return t; }
    }
    return {};
}
inline Bytes slice_model(const unsigned char* p,size_t n,const Target& t) {
    range(n,t.offset,t.size);
    return Bytes(p+t.offset,p+t.offset+t.size);
}

struct Layout {
    size_t data,mat,bone,mesh,face,buf,layout,tex,end;
    explicit Layout(const Bytes& f) {
        check(f.size()>=128 && !memcmp(f.data(),"FLVER\0L\0",8) && u32(f,8)==0x2001a);
        data=u32(f,12);
        mat=128+64ull*u32(f,20);
        bone=mat+32ull*u32(f,24);
        mesh=bone+128ull*u32(f,28);
        face=mesh+48ull*u32(f,32);
        buf=face+32ull*u32(f,80);
        layout=buf+32ull*u32(f,36);
        tex=layout+16ull*u32(f,84);
        end=tex+32ull*u32(f,88);
        check(end+32<=data && data+u32(f,16)<=f.size() && u32(f,32)<=1024);
    }
};
inline void check_faces(const Bytes& f,size_t k) {
    check(f.at(k+4)==0 && u32(f,k+24)==16 && u32(f,k+8)%3==0 &&
          u32(f,k+16)==2ull*u32(f,k+8));
    range(f.size(),size_t(u32(f,12))+u32(f,k+12),u32(f,k+16));
}
inline void invisible(Bytes& f,const Target& t) {
    Layout pos(f);
    for (size_t k=pos.face;k<pos.buf;k+=32) {
        check_faces(f,k);
        size_t a=pos.data+u32(f,k+12);
        std::fill(f.begin()+a,f.begin()+a+u32(f,k+16),0);
    }
    check(digest(f.data(),f.size())==wolf[t.index].sha);
}

struct Cut {
    uint32_t mesh;
    size_t faces=0, streams=0;
    std::vector<std::pair<Bytes,Bytes>> split;
    bool has_plain=false;
};

inline std::vector<Cut> select_faces(const Bytes& f,const Target& target,const Layout& src) {
    std::map<unsigned,const Surface*> masks;
    for (auto& r:held) if (target.name==r.name) masks.emplace(r.mesh,&r);
    const bool monk=target.name=="c5000" || target.name=="c5005";
    float grip=0;
    if (monk) {
        unsigned wrap=target.name=="c5000" ? 26 : 18;
        masks[wrap]=nullptr;
        for (size_t i=128;i<src.mat;i+=64)
            if (u16(f,i+28)==12 && fabs(real(f,i+8)+.963332f)<.0001f) grip=real(f,i+8);
        check(grip<0);
    }
    std::vector<Cut> result;
    Bytes streams;
    for (auto& item:masks) {
        const unsigned number=item.first;
        const auto *rule=item.second;
        check(number<u32(f,32));
        const size_t k=src.mesh+48*number;
        const size_t vb=src.buf+32ull*u32(f,u32(f,k+44));
        check(vb<src.layout && u32(f,k+40)>0 && u32(f,k+40)<=16);
        const auto count=u32(f,vb+12);
        const auto stride=u32(f,vb+8);
        check(count>0 && count<65536 && stride>=12 && stride<=256);
        if (rule) check(count==rule->vertices && rule->material==u32(f,k+4));
        const size_t v=src.data+u32(f,vb+28);
        range(f.size(),v,stride*count);
        for (size_t i=0;i<u32(f,k+40);++i) {
            const size_t header=src.buf+32ull*u32(f,u32(f,k+44)+4*i);
            check(header<src.layout && u32(f,header+12)==count);
            const size_t length=u32(f,header+24);
            check(length==uint64_t(count)*u32(f,header+8) && streams.size()+length<=f.size());
            append(streams,slice(f,src.data+u32(f,header+28),length));
        }
        Cut cut{number};
        cut.faces=u32(f,k+32);
        cut.streams=u32(f,k+40);
        check(cut.faces && cut.faces<=16);
        for (size_t j=0;j<cut.faces;++j) {
            const size_t q=src.face+32ull*u32(f,u32(f,k+36)+4*j);
            check(q<src.buf);
            check_faces(f,q);
            Bytes on,off;
            const size_t first=src.data+u32(f,q+12);
            const size_t last=first+u32(f,q+16);
            for (size_t z=first;z<last;z+=6) {
                bool blade=rule!=nullptr, front=monk;
                for (int a=0;a<3;++a) {
                    auto vertex=u16(f,z+a*2);
                    check(vertex<count);
                    if (blade) blade=(rule->mask[vertex/8] & (1u<<(vertex%8)))!=0;
                    if (front) front=real(f,v+stride*vertex+8)<=grip;
                }
                auto& part=blade||front ? on : off;
                part.insert(part.end(),f.begin()+z,f.begin()+z+6);
            }
            if (!u32(f,q)) check(!on.empty());
            if (!off.empty()) cut.has_plain=true;
            cut.split.emplace_back(std::move(off),std::move(on));
        }
        result.emplace_back(std::move(cut));
    }
    check(!result.empty() && digest(streams.data(),streams.size())==character[target.index].sha);
    return result;
}

inline void mark_weapon(Bytes& f,const Target& target);
inline int replace_model(Bytes& f,const Target& target) {
    if (target.part) invisible(f,target);
    else mark_weapon(f,target);
    return target.index;
}
} // namespace r3
#include "material.h"

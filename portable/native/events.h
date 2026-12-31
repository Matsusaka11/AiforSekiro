// Input is one of the fingerprinted PC 1.06 EMEVDs. Keep stock parameter
// replacements, event order, links, string data and instruction bodies intact.
// EMEVD stores an offset into a pool for each argument blob. Equal literals
// can share storage. This keeps the output inside the game's original buffer.
namespace r3 {
struct Call {
    uint32_t bank, number;
    Bytes args;
};
struct Script {
    Bytes row;
    std::vector<Call> calls;
};

inline size_t emit_map(Bytes& file, int map) {
    constexpr size_t first = 144, erow = 48, crow = 32;
    const size_t count = u32(file,16), commands = u32(file,32), cmd = u32(file,40);
    const size_t pool = u32(file,120), last = u32(file,88);
    const bool common = map < 0;
    check(u32(file,12)==file.size() && u32(file,24)==first && first+count*erow==cmd);
    check(cmd+commands*crow==pool && last==pool+u32(file,112) && last<=file.size());
    check(!u32(file,48) && !u32(file,64));
    std::vector<Script> scripts;
    size_t offset = cmd;
    for (size_t i=0;i<count;++i) {
        size_t k=first+i*erow;
        Script output{slice(file,k,erow),{}};
        check(offset==cmd+u32(file,k+16));
        for (uint32_t j=0;j<u32(file,k+8);++j) {
            const size_t n = u32(file,offset+8);
            size_t p = pool + (n ? u32(file,offset+16) : 0);
            check(p+n<=last && n%4==0 && u64(file,offset+24)==UINT64_MAX);
            output.calls.push_back({u32(file,offset),u32(file,offset+4),slice(file,p,n)});
            offset+=crow;
        }
        scripts.emplace_back(std::move(output));
    }
    check(offset==pool && (common || (!scripts.empty() && !u32(scripts[0].row,0))));
    size_t added = 0;
    for (const auto &event:events) {
        if (!common && event.map!=map) continue;
        if (!common) {
            Bytes args(event.shared ? 8 : 12);
            put(args,event.shared ? 0 : 4,event.shared ? event.shared : event.id);
            scripts[0].calls.push_back({2000,event.shared ? 6u : 0u,std::move(args)});
            ++added;
        }
        if (common!=bool(event.shared)) continue;
        const auto id=event.shared ? event.shared : event.id;
        for (const auto& script:scripts) check(u32(script.row,0)!=id);
        Script s{Bytes(erow),{}};
        put(s.row,0,id);
        put64(s.row,32,UINT64_MAX);
        put(s.row,40,event.rest);
        for (int j=event.offset;j<event.offset+event.length;++j) {
            const auto& c=extra[j];
            s.calls.push_back({c.bank,c.number,Bytes(c.args,c.args+c.length)});
        }
        scripts.emplace_back(std::move(s));
        if (common) ++added;
    }
    check(added && scripts.size()<=256);
    struct Longest {
        bool operator()(const Bytes& a,const Bytes& b) const {
            return a.size()!=b.size() ? a.size()>b.size() : a<b;
        }
    };
    size_t total = 0;
    std::map<Bytes,int,Longest> unique;
    for (const auto& s:scripts) {
        for (const auto& c:s.calls) if (!c.args.empty()) unique.emplace(c.args,-1);
        total+=s.calls.size();
    }
    const size_t code = first+scripts.size()*erow, start = code+total*crow;
    check(start<last);
    Bytes literals;
    for (auto& p:unique) {
        const auto& a=p.first;
        size_t k=0;
        for (;k+a.size()<=literals.size();k+=4)
            if (!memcmp(literals.data()+k,a.data(),a.size())) break;
        if (k+a.size()>literals.size()) {
            k=literals.size();
            literals.insert(literals.end(),a.begin(),a.end());
        }
        p.second=static_cast<int>(k);
    }
    check(start+literals.size()<=last);
    std::fill(file.begin()+first,file.begin()+last,0);
    put(file,16,scripts.size());
    put(file,32,total);
    put(file,40,code);
    put(file,56,start);
    put(file,72,start);
    put(file,112,last-start);
    put(file,120,start);
    size_t row=first;
    offset=code;
    for (const Script& s:scripts) {
        store(file,row,s.row);
        put(file,row+8,s.calls.size());
        put(file,row+16,offset-code);
        row+=erow;
        for (const auto& c:s.calls) {
            put(file,offset,c.bank);
            put(file,offset+4,c.number);
            put(file,offset+8,c.args.size());
            put64(file,offset+16,c.args.empty() ? UINT64_MAX : uint64_t(unique.at(c.args)));
            put64(file,offset+24,UINT64_MAX);
            offset+=crow;
        }
    }
    check(row==code && offset==start);
    store(file,start,literals);
    return added;
}
} // namespace r3

// Offline ME3 native mod for the PC 1.06 game only.
// Accept complete, ordinary game-decoded assets, never archive data.
// Return immediately for every unrelated model, map and texture.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <string>
#include <vector>
#include "MinHook.h"

namespace r3 {
using Bytes=std::vector<unsigned char>;
struct Instruction { uint32_t bank, number; int length; const char* args; };
struct Event { int map; uint32_t id, shared, rest; int offset, length; };
struct Part { const char *name,*sha; };
struct Surface { const char* name; uint32_t mesh, material, vertices; const char* mask; };
#include "rules.h"
struct Invalid {};
inline void check(bool ok) { if (!ok) throw Invalid{}; }
inline void range(size_t n,size_t p,size_t size) { check(p<=n && size<=n-p); }
inline uint32_t u32(const Bytes& b,size_t p) {
    range(b.size(),p,4);
    uint32_t v; std::memcpy(&v,b.data()+p,4); return v;
}
inline uint64_t u64(const Bytes& b,size_t p) {
    range(b.size(),p,8);
    uint64_t v; std::memcpy(&v,b.data()+p,8); return v;
}
inline void put(Bytes& b,size_t p,uint32_t v) {
    range(b.size(),p,4); std::memcpy(b.data()+p,&v,4);
}
inline void put64(Bytes& b,size_t p,uint64_t v) {
    range(b.size(),p,8); std::memcpy(b.data()+p,&v,8);
}
inline Bytes slice(const Bytes& b,size_t p,size_t n) {
    range(b.size(),p,n); return Bytes(b.begin()+p,b.begin()+p+n);
}
inline void store(Bytes& b,size_t p,const Bytes& a) {
    range(b.size(),p,a.size());
    std::copy(a.begin(),a.end(),b.begin()+p);
}
inline std::string digest(const void* p,size_t n) {
    unsigned char buf[32];
    BCRYPT_ALG_HANDLE algo=nullptr;
    BCRYPT_HASH_HANDLE hash=nullptr;
    check(n<=UINT32_MAX && BCryptOpenAlgorithmProvider(&algo,BCRYPT_SHA256_ALGORITHM,nullptr,0)==0);
    bool ok=BCryptCreateHash(algo,&hash,nullptr,0,nullptr,0,0)==0 &&
            BCryptHashData(hash,(PUCHAR)p,ULONG(n),0)==0 &&
            BCryptFinishHash(hash,buf,sizeof(buf),0)==0;
    if (hash) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algo,0);
    check(ok);
    const char* hex="0123456789abcdef";
    std::string out(64,'0');
    for (int i=0;i<32;i++) {out[i*2]=hex[buf[i]>>4]; out[i*2+1]=hex[buf[i]&15];}
    return out;
}
// No asset data, coordinates or inputs leave this module. A per-session
// progress record lets the controller verify the live game before enabling AI.
enum Field { VERSION, READY, TEXTURE, LIBRARY, MAPS, WOLF, ENEMY1, ENEMY2, ERRORS, FIELDS };
constexpr LONG version = 0x52333106;
static volatile LONG *status=nullptr;
// Keep the section's name alive until the game exits. A mapped view by
// itself is not sufficient for a later OpenFileMappingW from the launcher.
static HANDLE statusHandle=nullptr;
static void mark(Field field,unsigned value=1) {
    if (status) InterlockedOr(status+field,static_cast<LONG>(value));
}
} // namespace r3

#include "events.h"
#include "models.h"

namespace r3 {
static int modify(void* decoded,size_t n) noexcept {
    if (!decoded || n<144 || n>96*1024*1024) return 0;
    auto p=static_cast<unsigned char*>(decoded);
    int kind=0, map=-2;
    try {
        if (!memcmp(p,"EVD\0",4) && n<=512*1024) {
            auto hash=digest(p,n);
            if (hash==common_sha) map=-1;
            else for (unsigned k=0;k<std::size(map_hash);k++)
                if (hash==map_hash[k]) { map=int(k); break; }
            if (map==-2) return 0;
            kind=1;
        } else if (n==18818 && !memcmp(p,"TPF\0",4) && digest(p,n)==texture_sha) {
            kind=2;
        } else if (!memcmp(p,"BND4",4)) {
            auto target=identify(p,n);
            if (!target) return 0;
            kind=3;
            auto file=slice_model(p,n,target);
            const int id=replace_model(file,target);
            check(file.size()==target.size);
            std::memcpy(p+target.offset,file.data(),file.size());
            if (target.part) mark(WOLF,1u<<id);
            else mark(id<32?ENEMY1:ENEMY2,1u<<(id%32));
            return target.part ? 3 : 4;
        } else return 0;
        Bytes edit(p,p+n);
        if (kind==1) emit_map(edit,map);
        else texture(edit);
        check(edit.size()==n);
        std::memcpy(p,edit.data(),n);
        if (kind==2) mark(TEXTURE);
        else if (map<0) mark(LIBRARY);
        else mark(MAPS,1u<<map);
        return kind;
    } catch (...) {
        // In particular never expose a half-written model to the game.
        if (kind) mark(ERRORS,1u<<kind);
        return -1;
    }
}

using Codec = intptr_t(*)(const void*,intptr_t,void*,intptr_t,int,int,int,void*,intptr_t,
                            void*,void*,void*,intptr_t,int);
static Codec decode=nullptr;
static intptr_t after_decode(const void* src,intptr_t size,void* output,intptr_t capacity,
                            int safe,int crc,int log,void* base,intptr_t length,void* callback,
                            void* context,void* temp,intptr_t tempSize,int phase) {
    const auto n=decode(src,size,output,capacity,safe,crc,log,base,length,callback,
                        context,temp,tempSize,phase);
    if (n>0 && n==capacity && phase!=1) modify(output,static_cast<size_t>(n));
    return n;
}

static bool verified(HMODULE module,const wchar_t* filename,const char* expected) {
    wchar_t path[32768]={};
    DWORD len=GetModuleFileNameW(module,path,std::size(path));
    if (!len || len>=std::size(path)) return false;
    auto part=wcsrchr(path,L'\\');
    if (!part || _wcsicmp(part+1,filename)) return false;
    HANDLE f=CreateFileW(path,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_DELETE,nullptr,
                         OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if (f==INVALID_HANDLE_VALUE) return false;
    HANDLE h=CreateFileMappingW(f,nullptr,PAGE_READONLY,0,0,nullptr);
    LARGE_INTEGER bytes{};
    GetFileSizeEx(f,&bytes);
    CloseHandle(f);
    if (!h) return false;
    void* view=MapViewOfFile(h,FILE_MAP_READ,0,0,0);
    CloseHandle(h);
    if (!view) return false;
    bool ok=false;
    try { ok=digest(view,size_t(bytes.QuadPart))==expected; } catch (...) {}
    UnmapViewOfFile(view);
    return ok;
}

static bool start(HMODULE codec) {
    if (!codec || !verified(codec,L"oo2core_6_win64.dll",codec_sha)) return false;
    auto fn=GetProcAddress(codec,"OodleLZ_Decompress");
    if (!fn) return false;
    wchar_t label[100];
    swprintf(label,std::size(label),L"Local\\AiforSekiroPractice-%lu",GetCurrentProcessId());
    const DWORD bytes=sizeof(LONG)*FIELDS;
    HANDLE h=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,bytes,label);
    if (!h) return false;
    if (GetLastError()==ERROR_ALREADY_EXISTS) { CloseHandle(h); return false; }
    status=static_cast<volatile LONG*>(MapViewOfFile(h,FILE_MAP_WRITE,0,0,bytes));
    if (!status) { CloseHandle(h); return false; }
    statusHandle=h;
    mark(VERSION,version);
    // Only the compression library imported by this instance of the game.
    // No remote processes, executable patches, game archives or save files.
    if (MH_Initialize()!=MH_OK ||
        MH_CreateHook(reinterpret_cast<void*>(fn),reinterpret_cast<void*>(after_decode),
                      reinterpret_cast<void**>(&decode))!=MH_OK ||
        MH_EnableHook(reinterpret_cast<void*>(fn))!=MH_OK) {
        mark(ERRORS,1);
        return false;
    }
    mark(READY);
    return true;
}
#ifndef R3_TEST
static DWORD WINAPI init(void*) {
    if (!verified(nullptr,L"sekiro.exe",game_sha)) return 0;
    for (int i=0;i<3000;i++) {
        if (auto codec=GetModuleHandleW(L"oo2core_6_win64.dll")) {
            start(codec);
            break;
        }
        Sleep(10);
    }
    return 0;
}
#endif
} // namespace r3

#ifdef R3_TEST
extern "C" __declspec(dllexport) int r3_test_edit(void* p,size_t n) {return r3::modify(p,n);}
extern "C" __declspec(dllexport) int r3_test_start() {
    return r3::start(GetModuleHandleW(L"oo2core_6_win64.dll")) ? 1 : 0;
}
#else
BOOL WINAPI DllMain(HINSTANCE dll,DWORD reason,LPVOID) {
    if (reason==DLL_PROCESS_ATTACH) {
        // ME3 loads this mod only for the offline practice launch.
        HANDLE worker=CreateThread(nullptr,0,r3::init,nullptr,0,nullptr);
        if (worker) CloseHandle(worker);
    }
    return TRUE;
}
#endif

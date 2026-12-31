// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "FrWire.h"
#include <atomic>
#include <cstring>
namespace frmeta {
inline uint32_t signature(const void *data,unsigned n) {
    uint32_t h=2166136261u;
    for(unsigned i=0;i<n;++i)h=(h^static_cast<const uint8_t *>(data)[i])*16777619u;
    return h;
}
struct Label { uint16_t pixel,logical; uint64_t va; uint32_t hash; char name[40]; };
struct Labels {
    std::atomic_flag lock=ATOMIC_FLAG_INIT;
    Label table[1024]{};
    Label *get(uint64_t va) {return &table[((va>>7)^(va>>17))&1023u];}
    void put(uint64_t va,const char *label,const uint8_t *key,uint16_t pixel=0,uint16_t logical=0){
        if(!va||!label||lock.test_and_set(std::memory_order_acquire))return;
        Label &v=*get(va);
        v.va=va;v.pixel=pixel;v.logical=logical;v.hash=2166136261u;
        for(unsigned i=0;key&&i<32;++i)v.hash=(v.hash^key[i])*16777619u;
        unsigned i=0;
        for(;i<39 && label[i];++i){v.name[i]=label[i];v.hash=(v.hash^uint8_t(label[i]))*16777619u;}
        v.name[i]=0;
        lock.clear(std::memory_order_release);
    }
    void lookup(uint64_t va,FrPass &p) {
        if(!va||lock.test_and_set(std::memory_order_acquire))return;
        const auto &v=*get(va);
        if(v.va==va){p.tag=v.hash;p.pixelBytes=v.pixel;p.logical=v.logical;std::memcpy(p.name,v.name,sizeof(p.name));}
        lock.clear(std::memory_order_release);
    }
};
struct Trace {
    FrReport report;
    void reset(uint32_t generation,bool deep){
        report.version=FR_VERSION;report.generation=generation;report.deep=deep;
        report.count=report.total=report.phase=report.wait_ok=0;
        report.started=report.ended=0;
    }
    FrPass *add(Labels &labels,unsigned kind,uint64_t va,unsigned flags,uint32_t x,uint32_t y,uint32_t z,uint32_t start) {
        if(!report.generation)return nullptr;
        ++report.total;
        if(report.count>=FR_CAP)return nullptr; // prefix, always show total separately
        FrPass &p=report.pass[report.count++];
        p={};p.index=report.total;p.kind=uint16_t(kind);p.x=x;p.y=y;p.z=z;p.flags=uint16_t(flags);
        p.begin=start<2048?uint16_t(start):uint16_t(FR_NONE);p.end=FR_NONE;
        labels.lookup(va,p);return &p;
    }
    static void close(FrPass *p,uint32_t end){if(p && end<2048)p->end=uint16_t(end);}
    void progress(const volatile uint64_t *ticks,uint32_t count,bool ok) {
        report.phase=1;report.wait_ok=ok;
        report.started=report.ended=0;
        for(unsigned i=0;ticks && i<report.count;++i){
            auto &p=report.pass[i];
            if(p.begin>=count||p.begin>=2048)continue;
            const auto a=ticks[p.begin]; if(!a)continue;
            report.started|=1ULL<<i;
            if(p.end<count && p.end<2048 && p.end>p.begin && ticks[p.end]>=a)report.ended|=1ULL<<i;
        }
    }
};
}

// Differential test and cycle measurements. Build once per REFILL value.
#include "Vcoalescer.h"
#include "verilated_vcd_c.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using U = uint32_t;
struct Warp {
    U tag, mask;
    std::array<U,32> addr;
};
struct Beat {
    U base, lanes, words, tag;
    bool last;
};

// The oracle partitions a whole request up front, in first-seen order.
// It has no concept of cycles or a hardware priority encoder.
std::deque<Beat> golden(const Warp& w) {
    std::deque<Beat> groups;
    for (int lane=0; lane<32; ++lane) {
        const U bit = U(1)<<lane, addr=w.addr[lane], base=addr/32*32;
        if (!(w.mask & bit)) continue;
        auto it=std::find_if(groups.begin(),groups.end(),
                            [base](const Beat& s){return s.base==base;});
        if (it==groups.end()) {
            groups.push_back({base,0,0,w.tag,false});
            it=groups.end()-1;
        }
        it->lanes |= bit;
        it->words |= 1u<<((addr%32)/4);
    }
    if (!groups.empty()) groups.back().last=true;
    return groups;
}

Warp linear(U tag, U stride, U offset=0, U mask=~0u) {
    Warp w{tag & 65535u,mask,{}};
    for (U i=0;i<32;i++) w.addr[i]=0x1000+4*(i*stride+offset);
    return w;
}
std::vector<Warp> stimuli(std::mt19937& rng, U n) {
    std::vector<Warp> v={linear(0,1,0,0),linear(1,1),linear(2,1,1),
        linear(3,0),linear(4,8),linear(5,1,0,0x80000001),
        linear(6,0,7,0x80000000),linear(7,2,3,0x55555555)};
    // Ensure every mask population count and every sector count are hit.
    for (U i=1;i<=32;i++)
        v.push_back(linear(7+i,8,0,~0u>>(32-i)));
    for (U j=0;j<n;j++) {
        Warp w=linear(j+40,1);
        switch (rng()%6) {
            case 0: w.mask=1u<<(rng()%32); break;
            case 1: w.mask=U(rng()) & U(rng()); break;
            case 2: w.mask=U(rng()); break;
            case 3: w.mask=~(U(rng()) & U(rng())); break;
            default: break;
        }
        const U kind=rng()%5, base=U(rng())&~3u, stride=rng()%12;
        for (U i=0;i<32;i++) {
            switch (kind) {
                case 0: w.addr[i]=base; break;
                case 1: w.addr[i]=base+4*i*stride; break;
                case 2: w.addr[i]=base+4*(rng()%24); break;
                case 3: w.addr[i]=U(rng())&~3u; break;
                default: w.addr[i]=0xffffff80u+4*(rng()%32); break;
            }
        }
        v.push_back(w);
    }
    return v;
}

struct Stats {
    size_t cycles=0, sectors=0, stalls=0, overlap=0;
    std::array<unsigned,33> pops{}, counts{};
};
struct Sim {
    Vcoalescer d;
    VerilatedVcdC trace;
    bool dump, refill;
    uint64_t time=0;
    Sim(bool r, bool wave): dump(wave), refill(r) {
        if (dump) {
            Verilated::traceEverOn(true);
            d.trace(&trace,8);
            trace.open("waveform.vcd");
        }
    }
    ~Sim() { d.final(); if (dump) trace.close(); }
    void edge(bool clock) {
        d.clk=clock; d.eval();
        if (dump) trace.dump(time++);
    }
    void drive(const Warp& w) {
        d.in_tag=w.tag; d.in_mask=w.mask;
        for (int i=0;i<32;i++) d.in_addr[i]=w.addr[i];
    }
    void reset() {
        d.in_valid=0; d.out_ready=0; d.rst=1;
        edge(0); edge(1); d.rst=0;
    }
    void reset_test() {
        reset(); drive(linear(99,8)); d.in_valid=1;
        edge(0); edge(1); d.in_valid=0;
        for (int i=0;i<3;i++) {d.out_ready=1; edge(0); edge(1);}
        d.out_ready=0; edge(0);
        if (!d.out_valid || d.out_last) throw std::runtime_error("bad reset precondition");
        edge(1); reset(); edge(0);
        if (d.out_valid || !d.in_ready) throw std::runtime_error("reset did not cancel request");
    }
    Stats run(const std::vector<Warp>& v, std::mt19937* rng=nullptr) {
        reset();
        Stats s;
        size_t next=0;
        bool hold=false;
        std::deque<Beat> q;
        auto check=[&](bool ok, const char* what) {
            if (ok) return;
            std::cerr<<"FAIL cycle="<<s.cycles<<" accepted="<<next<<" field="<<what;
            if (!q.empty()) std::cerr<<" tag="<<q.front().tag<<" expected_base=0x"<<std::hex
                <<q.front().base<<" observed_base=0x"<<d.out_base<<std::dec;
            std::cerr<<"\n";
            throw std::runtime_error(what);
        };
        while (next<v.size() || !q.empty()) {
            check(s.cycles < v.size()*500+100,"timeout");
            if (!hold && next<v.size() && (!rng || (*rng)()%5)) hold=true;
            d.in_valid=hold;
            if (hold) drive(v[next]);
            d.out_ready=!rng || (*rng)()%100<63;
            edge(0);
            check(bool(d.out_valid)==!q.empty(),"out_valid");
            check(bool(d.in_ready)==(q.empty() || (refill && q.size()==1 && d.out_ready)),"in_ready");
            // Compare even on blocked cycles to catch instability under stalls.
            if (!q.empty()) {
                const auto& e=q.front();
                check(e.base==d.out_base,"sector");
                check(e.lanes==d.out_lanes,"lane mask");
                check(e.words==d.out_words,"word mask");
                check(e.tag==d.out_tag,"tag");
                check(e.last==bool(d.out_last),"last");
                if (d.out_ready) {s.sectors++; q.pop_front();}
                else s.stalls++;
            }
            if (d.in_ready && d.in_valid) {
                check(q.empty(),"overwritten vector");
                if (d.out_valid) s.overlap++;
                const auto& w=v[next++];
                q=golden(w); hold=false;
                s.pops[__builtin_popcount(w.mask)]++; s.counts[q.size()]++;
            }
            edge(1); s.cycles++;
        }
        d.in_valid=0; d.out_ready=1; edge(0);
        check(!d.out_valid,"orphan output");
        return s;
    }
};

int main(int argc, char** argv) try {
    Verilated::commandArgs(argc,argv);
    if (argc<3) throw std::runtime_error("arguments: refill(0|1) seed|bench|wave [count]");
    const bool refill=std::stoi(argv[1])!=0;
    const std::string mode=argv[2];
    Sim sim(refill,mode=="wave");
    if (mode=="replay") {
        if (argc!=4) throw std::runtime_error("expected trace path");
        std::ifstream src(argv[3]);
        std::string label;
        size_t n, expected;
        if (!src) throw std::runtime_error("no trace file");
        std::cout<<"case,requests,sectors,cycles\n";
        while (src>>label) {
            if (!(src>>n>>expected) || !n || n>2000000)
                throw std::runtime_error("bad trace header");
            std::vector<Warp> warps(n);
            for (size_t i=0;i<n;i++) {
                auto& w=warps[i];
                w.tag=U(i & 0xffff);
                if (!(src>>w.mask) || !w.mask) throw std::runtime_error("invalid mask");
                for (U& a:w.addr)
                    if (!(src>>a) || a%4) throw std::runtime_error("invalid address");
            }
            Stats s=sim.run(warps);
            if (s.sectors!=expected) throw std::runtime_error("sector count mismatch");
            std::cout<<label<<","<<n<<","<<s.sectors<<","<<s.cycles<<"\n";
        }
        return 0;
    }
    if (mode=="bench") {
        std::cout<<"pattern,warps,sectors,cycles,overlap_cycles\n";
        const char* names[]={"broadcast","unit","offset_one","stride2","stride4","stride8","even_lanes"};
        const U strides[]={0,1,1,2,4,8,1};
        for (int p=0;p<7;p++) {
            std::vector<Warp> v;
            for (U i=0;i<1024;i++)
                v.push_back(linear(i,strides[p],p==2,p==6?0x55555555u:~0u));
            auto s=sim.run(v);
            std::cout<<names[p]<<","<<v.size()<<","<<s.sectors<<","<<s.cycles<<","<<s.overlap<<"\n";
        }
        return 0;
    }
    sim.reset_test();
    bool wave=mode=="wave";
    U seed=wave?2027:std::stoul(mode), n=argc>3?std::stoul(argv[3]):20000;
    std::mt19937 data(seed), timing(seed^0x1248U);
    auto requests=stimuli(data,wave?0:n);
    if (wave) requests.resize(5);
    auto s=sim.run(requests,&timing);
    auto bins=[](auto& a){return std::count_if(a.begin(),a.end(),[](auto k){return k>0;});};
    std::cout<<"PASS refill="<<refill<<" seed="<<seed<<" vectors="<<requests.size()
             <<" output_sectors="<<s.sectors<<" stalled_cycles="<<s.stalls
             <<" simultaneous_transfers="<<s.overlap<<" active_lane_bins="<<bins(s.pops)
             <<"/33 sector_count_bins="<<bins(s.counts)<<"/33\n";
    if (!wave && (bins(s.pops)!=33 || bins(s.counts)!=33 || !s.stalls || (refill && !s.overlap)))
        throw std::runtime_error("missing mandatory functional coverage");
    return 0;
} catch (const std::exception& e) {std::cerr<<"Error: "<<e.what()<<"\n"; return 1;}

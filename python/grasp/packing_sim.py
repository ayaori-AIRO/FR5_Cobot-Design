"""Deterministic offline replay, no camera driver or motion interface."""
import argparse
import json
import random
from packing import DEFAULT_TARGET, BOX, BUFFER, ROOT, SIZES, batch, boundary, choices, priority


def region(zone):
    name = 'buffer' if zone == BUFFER else 'loading_box'
    return boundary(json.loads((ROOT/'config'/f'{name}_workspace.json').read_text()))


class Simulation:
    def __init__(self, target=DEFAULT_TARGET, seed=1):
        self.rng = random.Random(seed)
        self.target = target
        self.box, self.buffer, self.pending = [], [], []
        self.count = 0
        self.regions = {zone:region(zone) for zone in (BOX, BUFFER)}

    def unload(self, one=False):
        for item in sorted(self.buffer, key=priority):
            plans = choices(item,self.regions[BOX],self.box,normal_layers=None)
            if plans:
                self.box.append(dict(plans[0], zone=BOX))
                self.buffer.remove(item)
                if one:
                    return

    def step(self, items=None):
        n = min(self.target-self.count, 3)
        if not n:
            raise ValueError('공급 완료')
        if items is None:
            items = [dict(shape=self.rng.choice(list(SIZES)),
                          code=self.rng.choice('NHF')+str(self.rng.randint(1,5))) for _ in range(n)]
        if len(items) != n:
            raise ValueError('공급 수량 불일치')
        items = [dict(p,id=self.count+i+1) for i,p in enumerate(items)]
        ready = [p for p in items if p['code'][0] in 'NH']
        plans, rest = batch(ready,self.regions[BOX],self.box,normal_layers=None)
        self.box.extend(dict(p,zone=BOX) for p in plans)
        for p in rest+[item for item in items if item not in ready]:
            options = choices(p,self.regions[BUFFER],self.buffer,buffer=True,gap=12)
            if not options:
                self.unload(one=True)
                options = choices(p,self.regions[BUFFER],self.buffer,buffer=True,gap=12)
            if options:
                self.buffer.append(dict(options[0],zone=BUFFER))
            else:
                self.pending.append(p)
        self.count += n
        if self.count == self.target:
            self.unload()
        return dict(count=self.count, target=self.target, rows=self.box+self.buffer,
                    pending=self.pending, simulation=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--target', type=int, default=DEFAULT_TARGET)
    args = parser.parse_args()
    sim = Simulation(args.target,args.seed)
    while sim.count < sim.target:
        result = sim.step()
        print(f'공급 {sim.count} / 적재 {len(sim.box)} / 버퍼 {len(sim.buffer)} / 미배치 {len(sim.pending)}', flush=True)


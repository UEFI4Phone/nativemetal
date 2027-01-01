# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Print the largest stack frames of a built driver and fail above 256 KiB: python3 tools/check_stack.py <dylib>

A thread of an app has 512 KiB, and a frame that is too large ends the app without a message."""
import re, subprocess, sys
label = re.compile(r'^[0-9a-f]+ <(.*)>:$')
sub = re.compile(r'\bsub\s+(sp|x\d+),\s*sp,\s*#(0x[\da-f]+|\d+)(?:,\s*lsl\s+#(\d+))?')
pre = re.compile(r'\[sp,\s*#-(0x[\da-f]+|\d+)\]!')
symbols = {int(a,16): name for a, name in re.findall(r'^([0-9a-f]+) [Tt] (.+)$',
    subprocess.check_output(['nm','-n',sys.argv[1]],text=True),re.M)}
def split(lines):
    for line in lines:
        if m := re.match(r'^\s*([0-9a-f]+):',line):
            if at := symbols.get(int(m[1],16)): yield m[1]+' <'+at+'>:'
            elif "pacibsp" in line or "paciasp" in line: yield m[1]+" <prologue@"+m[1]+">:"
            yield line
def frames(lines):
    name = None
    size = probe = 0
    for line in lines:
        m = label.match(line)
        if m:
            if name: yield max(size, probe), name
            name, size, probe = m[1], 0, 0
        elif (m := sub.search(line)):
            n = int(m[2], 0) << int(m[3] or 0)
            if m[1] == 'sp':
                size += n
                if probe > size and n < 4096: probe += n
            else: probe = max(probe, size+n)
        elif (m := pre.search(line)):
            size += int(m[1],0)
    if name: yield max(size,probe), name
assert list(frames(['0 <rust>:', 'stp x29,x30,[sp, #-16]!', 'sub x9, sp, #64, lsl #12',
                    '4 <c>:', 'sub sp, sp, #0x41, lsl #12'])) == [(262160,'rust'),(266240,'c')]
with subprocess.Popen(['xcrun','llvm-objdump','-d','--no-show-raw-insn',sys.argv[1]],
                      stdout=subprocess.PIPE,text=True) as p:
    found = sorted(frames(split(p.stdout)),reverse=True)
    assert not p.wait()
assert len(found) > 500 and any('commit' in s for _,s in found)
for n,s in found[:8]: print(n,s)
print('functions:', len(found))
if found[0][0] > 256*1024: sys.exit('stack >256 KiB')

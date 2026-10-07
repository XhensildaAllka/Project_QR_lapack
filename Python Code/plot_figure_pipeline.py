import os

# --- High-Fidelity Replication of Figure 1: Parallel TSQR Mechanics ---
fig1_svg = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg width="1000" height="920" xmlns="http://www.w3.org/2000/svg">
  <style>
    .lbl-title { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 16px; font-weight: bold; fill: #000000; text-anchor: middle; }
    .lbl-math { font-family: "Times New Roman", Times, serif; font-size: 16px; font-style: italic; fill: #000000; text-anchor: middle; }
    .side-num { font-family: -apple-system, sans-serif; font-size: 18px; font-weight: bold; fill: #ffffff; }
    .side-text { font-family: -apple-system, sans-serif; font-size: 13px; font-weight: bold; fill: #000000; }
    .side-desc { font-family: -apple-system, sans-serif; font-size: 12px; fill: #333333; }
    .proc-box { fill: #ffffff; stroke: #2563eb; stroke-width: 1.5; rx: 6; }
    .proc-lbl { font-family: -apple-system, sans-serif; font-size: 13px; font-weight: bold; fill: #1e3a8a; text-anchor: middle; }
    .gray-btn { fill: #f3f4f6; stroke: #4b5563; stroke-width: 1; rx: 4; }
    .gray-lbl { font-family: -apple-system, sans-serif; font-size: 11px; font-weight: bold; fill: #1f2937; text-anchor: middle; }
    .purple-btn { fill: #f3e8ff; stroke: #7c3aed; stroke-width: 1; rx: 4; }
    .purple-lbl { font-family: -apple-system, sans-serif; font-size: 11px; font-weight: bold; fill: #6b21a8; text-anchor: middle; }
    .yellow-btn { fill: #fef9c3; stroke: #d97706; stroke-width: 1; rx: 4; }
    .yellow-lbl { font-family: -apple-system, sans-serif; font-size: 11px; fill: #78350f; text-anchor: middle; }
    .arrow-line { stroke: #000000; stroke-width: 1.2; fill: none; }
    .dash-line { stroke: #9ca3af; stroke-width: 1; stroke-dasharray: 4 3; fill: none; }
    .swimlane-border { stroke: #cbd5e1; stroke-width: 1; stroke-dasharray: 6 4; }
  </style>
  
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#000000"/>
    </marker>
  </defs>

  <line x1="20" y1="280" x2="980" y2="280" class="swimlane-border" />
  <line x1="20" y1="490" x2="980" y2="490" class="swimlane-border" />
  <line x1="20" y1="590" x2="980" y2="590" class="swimlane-border" />
  <line x1="20" y1="710" x2="980" y2="710" class="swimlane-border" />

  <text x="500" y="30" class="lbl-title">Tall-and-skinny matrix</text>
  <text x="500" y="52" class="lbl-math">S_q ∈ ℝ<tspan dy="-5" font-size="11px">n×m</tspan><tspan dy="5" font-size="16px"> with m = (q + 1)ℓ</tspan></text>
  
  <g transform="translate(340, 65)">
    <rect x="0" y="0" width="60" height="25" fill="#eff6ff" stroke="#2563eb" />
    <rect x="60" y="0" width="60" height="25" fill="#f0fdf4" stroke="#16a34a" />
    <rect x="120" y="0" width="60" height="25" fill="#fef9c3" stroke="#ca8a04" />
    <rect x="180" y="0" width="80" height="25" fill="#f3f4f6" stroke="#9ca3af" />
    <text x="220" y="17" font-family="sans-serif" font-size="14px" fill="#4b5563" text-anchor="middle">...</text>
    <rect x="260" y="0" width="60" height="25" fill="#fee2e2" stroke="#dc2626" />
    <path d="M 0,25 L -100,65" class="dash-line" />
    <path d="M 60,25 L -10,65" class="dash-line" />
    <path d="M 60,25 L 80,65" class="dash-line" />
    <path d="M 120,25 L 170,65" class="dash-line" />
    <path d="M 260,25 L 230,65" class="dash-line" />
    <path d="M 320,25 L 320,65" class="dash-line" />
  </g>

  <circle cx="40" cy="160" r="14" fill="#1e3a8a" />
  <text x="40" y="166" class="side-num" text-anchor="middle">1</text>
  <text x="65" y="155" class="side-text">Row-wise</text>
  <text x="65" y="172" class="side-text">distribution</text>

  <rect x="220" y="115" width="140" height="110" class="proc-box" />
  <text x="290" y="135" class="proc-lbl">MPI rank 0</text>
  <rect x="240" y="150" width="100" height="20" fill="#eff6ff" stroke="#2563eb" stroke-dasharray="1 1" />
  <text x="290" y="182" font-family="sans-serif" font-size="14px" fill="#2563eb" text-anchor="middle">⋮</text>
  <rect x="240" y="190" width="100" height="20" fill="#eff6ff" stroke="#2563eb" stroke-dasharray="1 1" />
  <line x1="205" y1="150" x2="205" y2="210" stroke="#000" stroke-width="1" />
  <line x1="200" y1="150" x2="210" y2="150" stroke="#000" stroke-width="1" />
  <line x1="200" y1="210" x2="210" y2="210" stroke="#000" stroke-width="1" />
  <text x="190" y="185" class="lbl-math">n_0</text>

  <rect x="430" y="115" width="140" height="110" class="proc-box" />
  <text x="500" y="135" class="proc-lbl">MPI rank 1</text>
  <rect x="450" y="150" width="100" height="20" fill="#f0fdf4" stroke="#16a34a" stroke-dasharray="1 1" />
  <text x="500" y="182" font-family="sans-serif" font-size="14px" fill="#16a34a" text-anchor="middle">⋮</text>
  <rect x="450" y="190" width="100" height="20" fill="#f0fdf4" stroke="#16a34a" stroke-dasharray="1 1" />
  <text x="400" y="185" class="lbl-math">n_1</text>

  <text x="635" y="170" font-family="sans-serif" font-size="28px" fill="#9ca3af" text-anchor="middle">...</text>

  <rect x="730" y="115" width="140" height="110" class="proc-box" />
  <text x="800" y="135" class="proc-lbl">MPI rank p-1</text>
  <rect x="750" y="150" width="100" height="20" fill="#fee2e2" stroke="#dc2626" stroke-dasharray="1 1" />
  <text x="800" y="182" font-family="sans-serif" font-size="14px" fill="#dc2626" text-anchor="middle">⋮</text>
  <rect x="750" y="190" width="100" height="20" fill="#fee2e2" stroke="#dc2626" stroke-dasharray="1 1" />
  <text x="700" y="185" class="lbl-math">n_p-1</text>
  
  <path d="M 885,120 L 895,120 L 895,220 L 885,220" fill="none" stroke="#000" stroke-width="1.2" />
  <text x="910" y="175" class="lbl-math" style="font-size:18px;">n</text>

  <circle cx="40" cy="350" r="14" fill="#1e3a8a" />
  <text x="40" y="356" class="side-num" text-anchor="middle">2</text>
  <text x="65" y="342" class="side-text">Local QR</text>
  <text x="65" y="359" class="side-text">factorizations</text>

  <line x1="290" y1="225" x2="290" y2="245" marker-end="url(#arr)" class="arrow-line" />
  <line x1="500" y1="225" x2="500" y2="245" marker-end="url(#arr)" class="arrow-line" />
  <line x1="800" y1="225" x2="800" y2="245" marker-end="url(#arr)" class="arrow-line" />

  <rect x="250" y="245" width="80" height="22" class="gray-btn" /> <text x="290" y="259" class="gray-lbl">Local QR</text>
  <rect x="460" y="245" width="80" height="22" class="gray-btn" /> <text x="500" y="259" class="gray-lbl">Local QR</text>
  <rect x="760" y="245" width="80" height="22" class="gray-btn" /> <text x="800" y="259" class="gray-lbl">Local QR</text>

  <line x1="290" y1="267" x2="290" y2="295" marker-end="url(#arr)" class="arrow-line" />
  <line x1="500" y1="267" x2="500" y2="295" marker-end="url(#arr)" class="arrow-line" />
  <line x1="800" y1="267" x2="800" y2="295" marker-end="url(#arr)" class="arrow-line" />

  <path d="M 270,335 L 310,335 L 310,300 Z" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
  <text x="330" y="325" class="lbl-math">R_0</text>
  
  <path d="M 480,335 L 520,335 L 520,300 Z" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.2" />
  <text x="540" y="325" class="lbl-math">R_1</text>
  
  <text x="635" y="320" font-family="sans-serif" font-size="24px" fill="#9ca3af" text-anchor="middle">...</text>

  <path d="M 780,335 L 820,335 L 820,300 Z" fill="#fee2e2" stroke="#dc2626" stroke-width="1.2" />
  <text x="845" y="325" class="lbl-math">R_p-1</text>

  <circle cx="40" cy="440" r="14" fill="#1e3a8a" />
  <text x="40" y="446" class="side-num" text-anchor="middle">3</text>
  <text x="65" y="425" class="side-text">Reduction tree</text>
  <text x="65" y="442" class="side-desc">(communication</text>
  <text x="65" y="457" class="side-desc">of R factors)</text>

  <line x1="300" y1="340" x2="350" y2="365" marker-end="url(#arr)" class="arrow-line" />
  <line x1="500" y1="340" x2="430" y2="365" marker-end="url(#arr)" class="arrow-line" />
  
  <rect x="345" y="365" width="50" height="22" class="purple-btn" /> <text x="370" y="379" class="purple-lbl">QR</text>
  <rect x="425" y="365" width="50" height="22" class="purple-btn" /> <text x="450" y="379" class="purple-lbl">QR</text>

  <line x1="370" y1="387" x2="415" y2="415" marker-end="url(#arr)" class="arrow-line" />
  <line x1="450" y1="387" x2="415" y2="415" marker-end="url(#arr)" class="arrow-line" />

  <path d="M 395,450 L 435,450 L 435,415 Z" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2" />
  <text x="465" y="440" class="lbl-math">R_0:1</text>

  <text x="590" y="400" font-family="sans-serif" font-size="24px" fill="#9ca3af" text-anchor="middle">...</text>
  <text x="655" y="395" class="lbl-math">R_p-2</text>
  <line x1="680" y1="340" x2="720" y2="365" marker-end="url(#arr)" class="arrow-line" />
  <line x1="800" y1="340" x2="740" y2="365" marker-end="url(#arr)" class="arrow-line" />
  <rect x="715" y="365" width="50" height="22" class="purple-btn" /> <text x="740" y="379" class="purple-lbl">QR</text>
  <line x1="740" y1="387" x2="740" y2="415" marker-end="url(#arr)" class="arrow-line" />
  <path d="M 725,450 L 765,450 L 765,415 Z" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.2" />
  <text x="805" y="440" class="lbl-math">R_p-2:p-1</text>

  <line x1="415" y1="450" x2="520" y2="515" marker-end="url(#arr)" class="arrow-line" />
  <line x1="745" y1="450" x2="540" y2="515" marker-end="url(#arr)" class="arrow-line" />

  <circle cx="40" cy="540" r="14" fill="#1e3a8a" />
  <text x="40" y="546" class="side-num" text-anchor="middle">4</text>
  <text x="65" y="525" class="side-text">Compute global</text>
  <text x="65" y="542" class="side-text">upper triangular</text>
  <text x="65" y="557" class="side-text">factor</text>

  <path d="M 510,550 L 550,550 L 550,515 Z" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.5" />
  <text x="570" y="540" class="lbl-math" style="font-weight:bold;">R</text>

  <line x1="530" y1="550" x2="530" y2="575" class="arrow-line" />
  <line x1="290" y1="575" x2="790" y2="575" stroke="#000" stroke-width="1.2" />
  <line x1="290" y1="575" x2="290" y2="615" marker-end="url(#arr)" class="arrow-line" />
  <line x1="500" y1="575" x2="500" y2="615" marker-end="url(#arr)" class="arrow-line" />
  <line x1="790" y1="575" x2="790" y2="615" marker-end="url(#arr)" class="arrow-line" />

  <circle cx="40" cy="650" r="14" fill="#1e3a8a" />
  <text x="40" y="656" class="side-num" text-anchor="middle">5</text>
  <text x="65" y="640" class="side-text">Back substitution</text>
  <text x="65" y="657" class="side-desc">(downward pass)</text>

  <rect x="230" y="615" width="120" height="32" class="yellow-btn" /> <text x="290" y="629" class="yellow-lbl">Solve triangular</text> <text x="290" y="642" class="yellow-lbl">systems</text>
  <rect x="440" y="615" width="120" height="32" class="yellow-btn" /> <text x="500" y="629" class="yellow-lbl">Solve triangular</text> <text x="500" y="642" class="yellow-lbl">systems</text>
  <rect x="730" y="615" width="120" height="32" class="yellow-btn" /> <text x="790" y="629" class="yellow-lbl">Solve triangular</text> <text x="790" y="642" class="yellow-lbl">systems</text>

  <line x1="290" y1="647" x2="290" y2="685" marker-end="url(#arr)" class="arrow-line" />
  <line x1="500" y1="647" x2="500" y2="685" marker-end="url(#arr)" class="arrow-line" />
  <line x1="790" y1="647" x2="790" y2="685" marker-end="url(#arr)" class="arrow-line" />

  <text x="635" y="635" font-family="sans-serif" font-size="24px" fill="#9ca3af" text-anchor="middle">...</text>
  <text x="635" y="710" font-family="sans-serif" font-size="24px" fill="#9ca3af" text-anchor="middle">...</text>

  <circle cx="40" cy="770" r="14" fill="#1e3a8a" />
  <text x="40" y="776" class="side-num" text-anchor="middle">6</text>
  <text x="65" y="755" class="side-text">Form global</text>
  <text x="65" y="772" class="side-text">orthonormal factor</text>

  <g transform="translate(240, 685)">
    <rect x="0" y="0" width="100" height="50" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
    <line x1="20" y1="0" x2="20" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="40" y1="0" x2="40" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="60" y1="0" x2="60" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="80" y1="0" x2="80" y2="50" stroke="#bfdbfe" stroke-width="0.5" />
    <line x1="0" y1="16" x2="100" y2="16" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="0" y1="33" x2="100" y2="33" stroke="#bfdbfe" stroke-width="0.5" />
    <text x="50" y="68" class="lbl-math">Q_0</text>
  </g>

  <g transform="translate(450, 685)">
    <rect x="0" y="0" width="100" height="50" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
    <line x1="20" y1="0" x2="20" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="40" y1="0" x2="40" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="60" y1="0" x2="60" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="80" y1="0" x2="80" y2="50" stroke="#bfdbfe" stroke-width="0.5" />
    <line x1="0" y1="16" x2="100" y2="16" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="0" y1="33" x2="100" y2="33" stroke="#bfdbfe" stroke-width="0.5" />
    <text x="50" y="68" class="lbl-math">Q_1</text>
  </g>

  <g transform="translate(740, 685)">
    <rect x="0" y="0" width="100" height="50" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
    <line x1="20" y1="0" x2="20" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="40" y1="0" x2="40" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="60" y1="0" x2="60" y2="50" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="80" y1="0" x2="80" y2="50" stroke="#bfdbfe" stroke-width="0.5" />
    <line x1="0" y1="16" x2="100" y2="16" stroke="#bfdbfe" stroke-width="0.5" /> <line x1="0" y1="33" x2="100" y2="33" stroke="#bfdbfe" stroke-width="0.5" />
    <text x="50" y="68" class="lbl-math">Q_p-1</text>
  </g>
</svg>
"""

# --- High-Fidelity Replication of Figure 2: Algorithmic Pipeline ---
fig2_svg = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg width="500" height="1060" xmlns="http://www.w3.org/2000/svg">
  <style>
    .wf-box { fill: #f8fafc; stroke: #0f172a; stroke-width: 1.2; rx: 6; }
    .wf-highlight { fill: #fffaf8; stroke: #ea580c; stroke-width: 1.5; stroke-dasharray: 5 4; rx: 6; }
    .title-txt { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 15px; font-weight: bold; fill: #000000; text-anchor: middle; }
    .math-txt { font-family: "Times New Roman", Times, serif; font-size: 15px; font-style: italic; fill: #000000; text-anchor: middle; }
    .desc-txt { font-family: -apple-system, sans-serif; font-size: 13px; fill: #1e293b; text-anchor: middle; }
    .arrow { stroke: #000000; stroke-width: 1.2; fill: none; }
    .grid-cell { stroke: #93c5fd; stroke-width: 0.5; }
  </style>

  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#000000"/>
    </marker>
  </defs>

  <rect x="20" y="10" width="460" height="110" class="wf-box" />
  <text x="250" y="34" class="title-txt">1. Random block initialization</text>
  <g transform="translate(110, 50)">
    <rect x="0" y="0" width="120" height="40" fill="#eff6ff" stroke="#2563eb" />
    <line x1="20" y1="0" x2="20" y2="40" class="grid-cell" /> <line x1="40" y1="0" x2="40" y2="40" class="grid-cell" /> <line x1="60" y1="0" x2="60" y2="40" class="grid-cell" /> <line x1="80" y1="0" x2="80" y2="40" class="grid-cell" /> <line x1="100" y1="0" x2="100" y2="40" class="grid-cell" />
    <line x1="0" y1="13" x2="120" y2="13" class="grid-cell" /> <line x1="0" y1="26" x2="120" y2="26" class="grid-cell" />
  </g>
  <text x="315" y="75" class="math-txt">Ω ∈ ℝ<tspan dy="-5" font-size="10px">n×ℓ</tspan></text>

  <line x1="250" y1="120" x2="250" y2="145" marker-end="url(#arr)" class="arrow" />

  <rect x="20" y="145" width="460" height="145" class="wf-box" />
  <text x="250" y="168" class="title-txt">2. Randomized block Krylov iterations</text>
  <g transform="translate(45, 185)">
    <rect x="0" y="0" width="35" height="45" fill="#eff6ff" stroke="#2563eb" /> <text x="17" y="62" class="math-txt" style="font-size:12px;">B_0 = Ω</text>
    <line x1="45" y1="22" x2="65" y2="22" marker-end="url(#arr)" class="arrow" />
    
    <rect x="75" y="0" width="35" height="45" fill="#f0fdf4" stroke="#16a34a" /> <text x="92" y="62" class="math-txt" style="font-size:12px;">B_1 = AB_0</text>
    <line x1="120" y1="22" x2="140" y2="22" marker-end="url(#arr)" class="arrow" />
    
    <rect x="150" y="0" width="35" height="45" fill="#fef9c3" stroke="#ca8a04" /> <text x="167" y="62" class="math-txt" style="font-size:12px;">B_2 = AB_1</text>
    <line x1="195" y1="22" x2="235" y2="22" marker-end="url(#arr)" class="arrow" />
    
    <text x="255" y="26" font-family="sans-serif" font-size="20px" fill="#4b5563" text-anchor="middle">...</text>
    <line x1="275" y1="22" x2="305" y2="22" marker-end="url(#arr)" class="arrow" />
    
    <rect x="315" y="0" width="35" height="45" fill="#fee2e2" stroke="#dc2626" /> <text x="332" y="62" class="math-txt" style="font-size:12px;">B_q = AB_q-1</text>
  </g>

  <line x1="250" y1="290" x2="250" y2="315" marker-end="url(#arr)" class="arrow" />

  <rect x="20" y="315" width="460" height="130" class="wf-box" />
  <text x="250" y="338" class="title-txt">3. Form tall-and-skinny basis matrix</text>
  <text x="250" y="365" class="math-txt">S_q = [B_0   B_1   B_2   ...   B_q] ∈ ℝ<tspan dy="-5" font-size="10px">n×m</tspan></text>
  <g transform="translate(130, 382)">
    <rect x="0" y="0" width="35" height="40" fill="#eff6ff" stroke="#2563eb" />
    <rect x="35" y="0" width="35" height="40" fill="#f0fdf4" stroke="#16a34a" />
    <rect x="70" y="0" width="35" height="40" fill="#fef9c3" stroke="#ca8a04" />
    <rect x="105" y="0" width="60" height="40" fill="#f3f4f6" stroke="#9ca3af" /><text x="135" y="24" font-family="sans-serif" font-size="14px" fill="#4b5563" text-anchor="middle">...</text>
    <rect x="165" y="0" width="35" height="40" fill="#fee2e2" stroke="#dc2626" />
  </g>

  <line x1="250" y1="445" x2="250" y2="470" marker-end="url(#arr)" class="arrow" />

  <rect x="20" y="470" width="460" height="120" class="wf-highlight" />
  <text x="250" y="495" class="title-txt" style="fill: #ea580c;">4. Orthogonalization (focus of this work)</text>
  <text x="250" y="522" class="desc-txt">Compute the orthogonal factor Q and upper triangular factor R from S_q</text>
  <text x="250" y="542" class="desc-txt">using QR factorization.</text>
  <text x="250" y="568" class="title-txt" style="font-size:14px; fill: #ea580c;">(Classical QR or TSQR)</text>

  <line x1="250" y1="590" x2="250" y2="615" marker-end="url(#arr)" class="arrow" />

  <rect x="20" y="615" width="460" height="75" class="wf-box" />
  <text x="250" y="640" class="title-txt">5. Orthonormal basis</text>
  <text x="250" y="665" class="math-txt">Q ∈ ℝ<tspan dy="-5" font-size="10px">n×m</tspan><tspan dy="5" font-size="15px">   with   Q</tspan><tspan dy="-5" font-size="10px">T</tspan><tspan dy="5" font-size="15px">Q = I</tspan><tspan dy="-5" font-size="10px">m</tspan></text>

  <line x1="250" y1="690" x2="250" y2="715" marker-end="url(#arr)" class="arrow" />

  <rect x="20" y="715" width="460" height="75" class="wf-box" />
  <text x="250" y="740" class="title-txt">6. Rayleigh-Ritz projection</text>
  <text x="250" y="765" class="math-txt">H = Q<tspan dy="-5" font-size="10px">T</tspan><tspan dy="5" font-size="15px">AQ ∈ ℝ</tspan><tspan dy="-5" font-size="10px">m×m</tspan></text>

  <line x1="250" y1="790" x2="250" y2="815" marker-end="url(#arr)" class="arrow" />

  <rect x="20" y="815" width="460" height="75" class="wf-box" />
  <text x="250" y="840" class="title-txt">7. Small eigenproblem</text>
  <text x="250" y="865" class="math-txt">Hy = yΘ</text>

  <line x1="250" y1="890" x2="250" y2="915" marker-end="url(#arr)" class="arrow" />

  <rect x="20" y="915" width="460" height="75" class="wf-box" />
  <text x="250" y="940" class="title-txt">8. Approximate dominant eigenpairs</text>
  <text x="250" y="965" class="math-txt">U = QY,   Θ</text>

</svg>
"""

with open("perfect_figure_tsqr.svg", "w", encoding="utf-8") as f:
    f.write(fig1_svg)

with open("perfect_figure_pipeline.svg", "w", encoding="utf-8") as f:
    f.write(fig2_svg)

print("Both vectors saved properly with text nodes fixed!")
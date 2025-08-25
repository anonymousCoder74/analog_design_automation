# net_pole_zero.py
# R/L/C + independent & controlled sources (E/G/F/H) pole–zero tool
# Features: H(s), poles/zeros, Bode, CSV export, PDF report, input impedance, resistor thermal noise

import sympy as sp
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

s = sp.symbols('s')

# =========================
# Core circuit data model
# =========================
class Netlist:
    """
    Elements:
      R name n1 n2 value            (Ohms)
      C name n1 n2 value            (Farads)
      L name n1 n2 value            (Henrys)
      V name n+ n- value            (Volts AC small-signal)
      I name n+ n- value            (Amps  AC small-signal, flows n+ -> n-)
      E name n+ n- nc+ nc- gain     (VCVS)
      G name n+ n- nc+ nc- gm       (VCCS)
      F name n+ n- VsrcName gain    (CCCS, controlled by current through a voltage source)
      H name n+ n- VsrcName r       (CCVS, Vout = r * I(VsrcName))
    """
    def __init__(self):
        self.elements = []       # list of dicts
        self.nodes = set()       # non-ground nodes
        self.vsrcs_meta = []     # names of all “voltage-source-like” elems (V/E/H) -> add current unknown

    def _norm(self, n):
        return '0' if n in ('0','gnd','GND') else n

    # Simple R/L/C/V/I
    def add(self, elem_type, name, n1, n2, value):
        t = elem_type.upper()
        n1 = self._norm(n1); n2 = self._norm(n2)
        if t not in ('R','L','C','V','I'):
            raise ValueError("Use add_vcvs/add_vccs/add_cccs/add_ccvs for controlled sources.")
        el = {'type': t, 'name': name, 'n1': n1, 'n2': n2, 'value': float(value)}
        self.elements.append(el)
        if t == 'V':
            self.vsrcs_meta.append(name)
        if n1 != '0': self.nodes.add(n1)
        if n2 != '0': self.nodes.add(n2)

    # Controlled sources
    def add_vcvs(self, name, n_plus, n_minus, nc_plus, nc_minus, gain):
        n_plus = self._norm(n_plus); n_minus = self._norm(n_minus)
        nc_plus = self._norm(nc_plus); nc_minus = self._norm(nc_minus)
        el = {'type': 'E', 'name': name, 'n1': n_plus, 'n2': n_minus, 'cp': nc_plus, 'cn': nc_minus, 'gain': float(gain)}
        self.elements.append(el)
        self.vsrcs_meta.append(name)
        for n in (n_plus, n_minus, nc_plus, nc_minus):
            if n != '0': self.nodes.add(n)

    def add_vccs(self, name, n_plus, n_minus, nc_plus, nc_minus, gm):
        n_plus = self._norm(n_plus); n_minus = self._norm(n_minus)
        nc_plus = self._norm(nc_plus); nc_minus = self._norm(nc_minus)
        el = {'type': 'G', 'name': name, 'n1': n_plus, 'n2': n_minus, 'cp': nc_plus, 'cn': nc_minus, 'gm': float(gm)}
        self.elements.append(el)
        for n in (n_plus, n_minus, nc_plus, nc_minus):
            if n != '0': self.nodes.add(n)

    def add_cccs(self, name, n_plus, n_minus, ctrl_vsrc_name, gain):
        n_plus = self._norm(n_plus); n_minus = self._norm(n_minus)
        el = {'type': 'F', 'name': name, 'n1': n_plus, 'n2': n_minus, 'ctrl': ctrl_vsrc_name, 'gain': float(gain)}
        self.elements.append(el)
        for n in (n_plus, n_minus):
            if n != '0': self.nodes.add(n)

    def add_ccvs(self, name, n_plus, n_minus, ctrl_vsrc_name, r):
        n_plus = self._norm(n_plus); n_minus = self._norm(n_minus)
        el = {'type': 'H', 'name': name, 'n1': n_plus, 'n2': n_minus, 'ctrl': ctrl_vsrc_name, 'r': float(r)}
        self.elements.append(el)
        self.vsrcs_meta.append(name)
        for n in (n_plus, n_minus):
            if n != '0': self.nodes.add(n)

    def node_order(self):
        return sorted(list(self.nodes))


# =========================
# MNA assembly
# =========================
def _value_to_admittance(t, val):
    if t == 'R': return sp.nsimplify(1.0/val)
    if t == 'C': return sp.nsimplify(val) * s
    if t == 'L': return 1/(sp.nsimplify(val)*s)
    raise ValueError("Unsupported passive type for admittance")

def build_mna(net: Netlist):
    node_list = net.node_order()
    n = len(node_list)
    vsrc_names = list(net.vsrcs_meta)
    m = len(vsrc_names)
    node_index = {node: i for i, node in enumerate(node_list)}
    vsrc_index = {vsrc_names[i]: n + i for i in range(m)}
    N = n + m
    Y = sp.zeros(N, N)
    b = sp.zeros(N, 1)

    def idx(node):
        if node == '0': return None
        return node_index[node]

    # Passives (R/C/L) as admittances
    for el in net.elements:
        t = el['type']
        if t in ('R','C','L'):
            y = _value_to_admittance(t, el['value'])
            a = idx(el['n1']); bb = idx(el['n2'])
            if a is not None: Y[a,a] += y
            if bb is not None: Y[bb,bb] += y
            if a is not None and bb is not None:
                Y[a,bb] -= y; Y[bb,a] -= y

    # Independent current sources (I) → RHS
    for el in net.elements:
        if el['type'] == 'I':
            a = idx(el['n1']); bb = idx(el['n2']); val = sp.nsimplify(el['value'])
            if a is not None:  b[a,0] -= val
            if bb is not None: b[bb,0] += val

    # VCCS (G) → transconductance stamp
    for el in net.elements:
        if el['type'] == 'G':
            g = sp.nsimplify(el['gm'])
            p = idx(el['n1']); n_ = idx(el['n2']); cp = idx(el['cp']); cn = idx(el['cn'])
            if p  is not None and cp is not None: Y[p, cp] += g
            if p  is not None and cn is not None: Y[p, cn] -= g
            if n_ is not None and cp is not None: Y[n_,cp] -= g
            if n_ is not None and cn is not None: Y[n_,cn] += g

    # Voltage-source-like (V/E/H) → add rows/cols
    for el in net.elements:
        if el['type'] in ('V','E','H'):
            name = el['name']; row = vsrc_index[name]
            p = idx(el['n1']); n_ = idx(el['n2'])
            if p  is not None: Y[p, row] += 1; Y[row, p] += 1
            if n_ is not None: Y[n_,row] -= 1; Y[row,n_] -= 1
            if el['type'] == 'V':
                b[row,0] += sp.nsimplify(el['value'])
            elif el['type'] == 'E':
                cp = idx(el['cp']); cn = idx(el['cn']); A = sp.nsimplify(el['gain'])
                if cp is not None: Y[row,cp] -= A
                if cn is not None: Y[row,cn] += A
            elif el['type'] == 'H':
                r = sp.nsimplify(el['r']); ctrl = el['ctrl']
                if ctrl not in vsrc_index:
                    raise ValueError(f"CCVS {name} refers to unknown voltage source '{ctrl}'")
                Y[row, vsrc_index[ctrl]] -= r

    # CCCS (F) → controlled by current through a voltage source
    for el in net.elements:
        if el['type'] == 'F':
            beta = sp.nsimplify(el['gain']); ctrl = el['ctrl']
            if ctrl not in vsrc_index:
                raise ValueError(f"CCCS {el['name']} refers to unknown voltage source '{ctrl}'")
            p = idx(el['n1']); n_ = idx(el['n2']); col = vsrc_index[ctrl]
            if p  is not None: Y[p, col]  += beta
            if n_ is not None: Y[n_, col] -= beta

    return Y, b, node_index, vsrc_index


# =========================
# Transfer function & P/Z
# =========================
def transfer_function(net: Netlist, out_node: str):
    Y, rhs, node_index, _ = build_mna(net)
    if out_node in ('GND','gnd'): out_node = '0'
    if out_node != '0' and out_node not in node_index:
        raise ValueError(f"Unknown output node '{out_node}'. Known: {list(node_index.keys())}")
    x = sp.simplify(Y.LUsolve(rhs))
    vout = sp.Integer(0) if out_node == '0' else sp.simplify(x[node_index[out_node], 0])
    H = sp.simplify(vout)
    num, den = sp.fraction(H)
    num = sp.expand(num); den = sp.expand(den)
    den_poly = sp.Poly(den, s); num_poly = sp.Poly(num, s)
    if den_poly.LC() != 0:
        gain = den_poly.LC()
        den_poly = den_poly.monic()
        num_poly = sp.Poly(sp.simplify(num_poly.as_expr() / gain), s)
    return H, num_poly, den_poly

def poles_zeros(num_poly: sp.Poly, den_poly: sp.Poly):
    try:
        z_dict = sp.roots(num_poly)
        p_dict = sp.roots(den_poly)
        zeros = []; poles = []
        for r,m in z_dict.items(): zeros += [complex(r.evalf())]*int(m)
        for r,m in p_dict.items(): poles += [complex(r.evalf())]*int(m)
    except Exception:
        zeros = [complex(z) for z in sp.nroots(num_poly.as_expr())]
        poles = [complex(p) for p in sp.nroots(den_poly.as_expr())]
    return zeros, poles

def format_modes(vals):
    out = []
    for v in vals:
        sigma = v.real
        omega = v.imag
        out.append({
            "s": v,
            "tau_s": (-1.0/sigma) if sigma != 0 else None,
            "f_hz": (abs(omega)/(2*math.pi)) if omega != 0 else 0.0,
            "f_break_hz": (abs(v)/(2*math.pi)) if v != 0 else 0.0,
            "Q": None
        })
    return out


# =========================
# Frequency response (Bode)
# =========================
def bode(net: Netlist, out_node: str, w=np.logspace(1,6,1000)*2*np.pi):
    H, num, den = transfer_function(net, out_node)
    num_fn = sp.lambdify(s, num.as_expr(), 'numpy')
    den_fn = sp.lambdify(s, den.as_expr(), 'numpy')
    jw = 1j*w
    Hvals = num_fn(jw) / den_fn(jw)
    Hvals = np.asarray(Hvals)
    if Hvals.ndim == 0:
        Hvals = np.ones_like(jw) * complex(Hvals)
    mag = 20*np.log10(np.abs(Hvals))
    phase = np.unwrap(np.angle(Hvals)) * 180/np.pi
    return w, mag, phase

def plot_bode(w, mag, phase, title="Bode Magnitude & Phase"):
    plt.figure(figsize=(7,4))
    plt.semilogx(w/(2*np.pi), mag)
    plt.xlabel("Frequency (Hz)"); plt.ylabel("Magnitude (dB)")
    plt.title(title + " (Magnitude)"); plt.grid(True, which='both'); plt.show()
    plt.figure(figsize=(7,4))
    plt.semilogx(w/(2*np.pi), phase)
    plt.xlabel("Frequency (Hz)"); plt.ylabel("Phase (deg)")
    plt.title(title + " (Phase)"); plt.grid(True, which='both'); plt.show()


# =========================
# Pretty console summary
# =========================
def analyze_and_print(net, out_node='out', title="Network"):
    H, num_poly, den_poly = transfer_function(net, out_node)
    zeros, poles = poles_zeros(num_poly, den_poly)
    z_modes = format_modes(zeros)
    p_modes = format_modes(poles)

    print(f"=== {title} ===")
    print("Nodes:", sorted(list(net.nodes)))
    print("\nTransfer function H(s) = Vout(s) / [source amplitudes]")
    print("Numerator:", num_poly.as_expr())
    print("Denominator:", den_poly.as_expr())
    print("\nZeros (s-plane):")
    for m in z_modes:
        print(f"  s = {m['s']:.6g}, f_imag = {m['f_hz']:.3g} Hz, f_break = {m['f_break_hz']:.3g} Hz, tau = {m['tau_s']} s")
    print("Poles (s-plane):")
    for m in p_modes:
        print(f"  s = {m['s']:.6g}, f_imag = {m['f_hz']:.3g} Hz, f_break = {m['f_break_hz']:.3g} Hz, tau = {m['tau_s']} s")
    return H, num_poly, den_poly, zeros, poles


# =========================
# SPICE-like parser
# =========================
def parse_netlist(text):
    """
    Lines (case-insensitive). Comments: *, ;, #.
      R name n1 n2 value
      C name n1 n2 value
      L name n1 n2 value
      V name n+ n- value
      I name n+ n- value
      E name n+ n- nc+ nc- gain
      G name n+ n- nc+ nc- gm
      F name n+ n- VctrlName gain
      H name n+ n- VctrlName r
    Shorthand allowed (R1 n1 n2 1k). Units: g,k,m,u,n,p.
    """
    unit = {'g':1e9,'k':1e3,'m':1e-3,'u':1e-6,'n':1e-9,'p':1e-12}
    def parse_val(v):
        v = v.strip()
        try:
            return float(v)
        except ValueError:
            if v[-1].lower() in unit:
                return float(v[:-1]) * unit[v[-1].lower()]
            return float(v)

    net = Netlist()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in ('*',';','#'):
            continue
        parts = line.split()
        t = parts[0].upper()
        if t in ('R','C','L','V','I'):
            _, name, n1, n2, val = parts[0], parts[1], parts[2], parts[3], parts[4]
            net.add(t, name, n1, n2, parse_val(val))
        elif t == 'E':
            _, name, p, n_, cp, cn, A = parts[:7]
            net.add_vcvs(name, p, n_, cp, cn, parse_val(A))
        elif t == 'G':
            _, name, p, n_, cp, cn, gm = parts[:7]
            net.add_vccs(name, p, n_, cp, cn, parse_val(gm))
        elif t == 'F':
            _, name, p, n_, vname, beta = parts[:6]
            net.add_cccs(name, p, n_, vname, parse_val(beta))
        elif t == 'H':
            _, name, p, n_, vname, r = parts[:6]
            net.add_ccvs(name, p, n_, vname, parse_val(r))
        else:
            token = parts[0]; t_inf = token[0].upper()
            if t_inf in ('R','C','L','V','I'):
                name, n1, n2, val = parts[0], parts[1], parts[2], parts[3]
                net.add(t_inf, name, n1, n2, parse_val(val))
            else:
                raise ValueError(f"Unknown element type in line: {raw}")
    return net


# =========================
# CSV export
# =========================
def export_pz_csv(net, out_nodes, path):
    import csv
    rows = []
    for node in out_nodes:
        H, num, den = transfer_function(net, node)
        z, p = poles_zeros(num, den)
        for kind, lst in (('zero', z), ('pole', p)):
            for spt in lst:
                rows.append({
                    "output": node,
                    "type": kind,
                    "s_real": spt.real,
                    "s_imag": spt.imag,
                    "f_break_hz": abs(spt)/(2*math.pi) if spt else 0.0,
                    "tau_s": (-1.0/spt.real) if spt.real!=0 else float('inf'),
                    "num_poly": str(num.as_expr()),
                    "den_poly": str(den.as_expr())
                })
    fieldnames = ["output","type","s_real","s_imag","f_break_hz","tau_s","num_poly","den_poly"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows: w.writerow(r)
    return path


# =========================
# PDF reports
# =========================
def _pz_pages(pdf, net, node):
    H, num, den = transfer_function(net, node)
    z, p = poles_zeros(num, den)

    # Equations page (math for H, text for polys)
    fig = plt.figure(figsize=(8.3, 11.7)); fig.suptitle(f"Equations — {node}", fontsize=14)
    numl = sp.latex(num.as_expr()); denl = sp.latex(den.as_expr())
    fig.text(0.08, 0.88, r"$H(s) = \dfrac{%s}{%s}$" % (numl, denl), fontsize=12)
    fig.text(0.08, 0.80, "Numerator(s): "   + str(num.as_expr()), fontsize=10)
    fig.text(0.08, 0.76, "Denominator(s): " + str(den.as_expr()), fontsize=10)
    pdf.savefig(fig); plt.close(fig)

    # Poles & Zeros page (text table)
    fig = plt.figure(figsize=(8.3, 11.7)); fig.suptitle(f"Poles & Zeros — {node}", fontsize=14)
    y = 0.88; fig.text(0.08, y, "Zeros:", fontsize=11); y -= 0.04
    import math as _m
    if z:
        for spt in z:
            fb = abs(spt)/(2*_m.pi) if spt != 0 else 0.0
            tau = (-1.0/spt.real) if spt.real!=0 else float('inf')
            fig.text(0.10, y, f"s = {spt:.6g},  f_break = {fb:.4g} Hz,  tau = {tau:.4g} s", fontsize=9); y -= 0.03
    else:
        fig.text(0.10, y, "(none)", fontsize=9); y -= 0.03
    y -= 0.02; fig.text(0.08, y, "Poles:", fontsize=11); y -= 0.04
    if p:
        for spt in p:
            fb = abs(spt)/(2*_m.pi) if spt != 0 else 0.0
            tau = (-1.0/spt.real) if spt.real!=0 else float('inf')
            fig.text(0.10, y, f"s = {spt:.6g},  f_break = {fb:.4g} Hz,  tau = {tau:.4g} s", fontsize=9); y -= 0.03
    else:
        fig.text(0.10, y, "(none)", fontsize=9); y -= 0.03
    pdf.savefig(fig); plt.close(fig)

    # Bode magnitude
    w = np.logspace(1, 6, 1000) * 2*np.pi
    w, mag, phase = bode(net, node, w)
    fig = plt.figure(figsize=(8.3, 5.2)); ax = fig.add_subplot(111)
    ax.semilogx(w/(2*np.pi), mag)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Magnitude (dB)")
    ax.set_title(f"Bode Magnitude — {node}")
    ax.grid(True, which='both'); pdf.savefig(fig); plt.close(fig)

    # Bode phase
    fig = plt.figure(figsize=(8.3, 5.2)); ax = fig.add_subplot(111)
    ax.semilogx(w/(2*np.pi), phase)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Phase (deg)")
    ax.set_title(f"Bode Phase — {node}")
    ax.grid(True, which='both'); pdf.savefig(fig); plt.close(fig)

def report_pdf(net, out_nodes, title, pdf_path):
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.3, 11.7)); fig.suptitle(title, fontsize=16)
        txt = "Outputs: " + ", ".join(out_nodes) + "\n" + "Nodes: " + ", ".join(sorted(list(net.nodes)))
        fig.text(0.08, 0.9, txt, va='top', fontsize=11)
        pdf.savefig(fig); plt.close(fig)
        for node in out_nodes:
            _pz_pages(pdf, net, node)
    return pdf_path

def report_pdf_multi(nets_dict, pdf_path):
    """nets_dict = { 'Section Title': (net, [out_nodes]) }"""
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.3, 11.7)); fig.suptitle("Pole-Zero Report (Multi)", fontsize=16)
        bullets = "\n".join([f"- {k}: outputs {', '.join(v[1])}" for k,v in nets_dict.items()])
        fig.text(0.08, 0.9, bullets, va='top', fontsize=11)
        pdf.savefig(fig); plt.close(fig)
        for title, (net, outs) in nets_dict.items():
            fig = plt.figure(figsize=(8.3, 11.7)); fig.suptitle(title, fontsize=16)
            fig.text(0.08, 0.90, "Outputs: " + ", ".join(outs), fontsize=11)
            fig.text(0.08, 0.86, "Nodes: " + ", ".join(sorted(list(net.nodes))), fontsize=10)
            pdf.savefig(fig); plt.close(fig)
            for node in outs:
                _pz_pages(pdf, net, node)
    return pdf_path


# =========================
# Input impedance Z_in(s)
# =========================
def input_impedance(net: Netlist, port_p: str, port_n: str = '0'):
    # Clone
    clone = Netlist()
    clone.elements   = list(net.elements)
    clone.nodes      = set(net.nodes)
    clone.vsrcs_meta = list(net.vsrcs_meta)
    # 1 A test source p->n
    clone.add('I','I_TEST', port_p, port_n, 1.0)
    Y, b, node_index, _ = build_mna(clone)
    x = sp.simplify(Y.LUsolve(b))

    def vidx(nm):
        if nm in ('0','gnd','GND'): return None
        return node_index[nm]

    vp = sp.Integer(0) if port_p in ('0','gnd','GND') else sp.simplify(x[vidx(port_p),0])
    vn = sp.Integer(0) if port_n in ('0','gnd','GND') else sp.simplify(x[vidx(port_n),0])
    Z = sp.simplify(vp - vn)  # since I=1 A

    num, den = sp.fraction(sp.simplify(Z))
    num = sp.expand(num); den = sp.expand(den)
    den_poly = sp.Poly(den, s); num_poly = sp.Poly(num, s)
    if den_poly.LC() != 0:
        gain = den_poly.LC(); den_poly = den_poly.monic()
        num_poly = sp.Poly(sp.simplify(num_poly.as_expr()/gain), s)
    return Z, num_poly, den_poly


# =========================
# Resistor thermal noise
# =========================
def _eval_matrix(M, w):
    Ms = np.empty(M.shape, dtype=complex)
    jw = 1j*w
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            Ms[i,j] = complex(sp.N(M[i,j].subs({s: jw})))
    return Ms

def noise_psd_resistors(net: Netlist, out_node: str, w, T=300.0, k=1.380649e-23):
    """
    One-sided output voltage noise PSD due to thermal noise of resistors only.
    Model each resistor R between a and b as a parallel current source a->b with PSD Si = 4 k T / R [A^2/Hz].
    Returns: (w, Sv_out) with Sv_out in V^2/Hz at each frequency in w.
    """
    Ysym, bsym, node_index, _ = build_mna(net)

    def vidx(nm):
        if nm in ('0','gnd','GND'): return None
        return node_index[nm]

    if out_node not in ('0','gnd','GND') and out_node not in node_index:
        raise ValueError(f"Unknown output node '{out_node}'")

    out_idx = vidx(out_node)
    resistors = [el for el in net.elements if el['type']=='R']
    Sv = np.zeros_like(w, dtype=float)

    for ii, wi in enumerate(w):
        Y = _eval_matrix(Ysym, wi)
        Sv_accum = 0.0
        for el in resistors:
            R = float(el['value']); Si = 4*k*T/R
            rhs = np.zeros((Y.shape[0],1), dtype=complex)
            a = vidx(el['n1']); b = vidx(el['n2'])
            if a is not None: rhs[a,0] -= 1.0
            if b is not None: rhs[b,0] += 1.0
            try:
                x = np.linalg.solve(Y, rhs)
            except np.linalg.LinAlgError:
                continue
            vout = 0.0 if out_node in ('0','gnd','GND') else x[out_idx,0]
            Sv_accum += (abs(vout)**2) * Si
        Sv[ii] = Sv_accum.real
    return w, Sv

def integrate_noise(w, Sv, fmin=None, fmax=None):
    """
    Integrate one-sided PSD [V^2/Hz] over frequency to get RMS noise [V_rms].
    """
    f = w/(2*np.pi)
    if fmin is None: fmin = float(f.min())
    if fmax is None: fmax = float(f.max())
    sel = (f >= fmin) & (f <= fmax)
    vrms2 = np.trapz(Sv[sel], f[sel])
    return math.sqrt(max(vrms2, 0.0))


# =========================
# End of module
# =========================
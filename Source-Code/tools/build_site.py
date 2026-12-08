"""Build the unified static manual from the five supplied source snapshots."""
import ast
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Source-Code"
BASELINE = "524dbb2"
VERSIONS = ["OOPS-DESC-lhq", "OOPS-DESC-lyh", "OOPS-SIMSOPT-lhq", "OOPS-SIMSOPT-lyh", "SIMSOPT-lyh-OPTextcur"]
NAV = [
    ("OOPS应用", "index.html", [("DESC · lhq", "Source-Code/desc-lhq.html"),
        ("DESC · lyh", "Source-Code/desc-lyh.html"), ("SIMSOPT · lhq", "Source-Code/simsopt-lhq.html"),
        ("SIMSOPT · lyh", "Source-Code/simsopt-lyh.html")]),
    ("simsopt优化extcur", "Source-Code/extcur.html", [("VMEC接口与电流自由度", "Source-Code/extcur.html")]),
    ("算例", "Target-scan/index.html", [("Target扫参与图集", "Target-scan/index.html"),
        ("复现与数值核验", "Target-scan/reproduce.html")]),
]
REFS = '''<h2 id="references">参考文献</h2><ol>
<li>Hengqian Liu et al., <a href="https://arxiv.org/abs/2502.09350v2">Optimizing stellarators with hidden symmetry</a>, arXiv:2502.09350v2. OOPS统一的等值线直化与谱优化框架；旧源码注释保留了早期题名。</li>
<li>Hengqian Liu, Guodong Yu, José Luis Velasco, Caoxiang Zhu, <a href="https://arxiv.org/abs/2603.12139v1">Optimization of stellarator configurations combining omnigenity and piecewise omnigenity</a>, arXiv:2603.12139v1. 混合omnigenity/pwO位型与squeezing构造。</li>
<li>M. Landreman and P. J. Catto, <a href="https://doi.org/10.1063/1.3693187">Omnigenity as generalized quasisymmetry</a>, Physics of Plasmas 19, 056103 (2012).</li>
<li>J. R. Cary and S. G. Shasharina, <a href="https://doi.org/10.1103/PhysRevLett.78.674">Helical Plasma Confinement Devices with Good Confinement Properties</a>, Physical Review Letters 78, 674 (1997).</li>
</ol>'''


def e(text):
    return html.escape(str(text))


def href(page, dest):
    import posixpath
    return posixpath.relpath(dest, str(Path(page).parent))


def table(headers, rows, cls=""):
    return '<div class="table-scroll"><table class="'+cls+'"><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def code(text):
    return '<pre><code>'+e(text.strip())+'</code></pre>'


def source(path, line=None):
    url = "https://github.com/Yihui-L/OOPS-websites/blob/main/Source-Code/"+path
    return '<a href="'+url+(f'#L{line}' if line else '')+'"><code>'+e(path)+(f':{line}' if line else '')+'</code></a>'


PARAMS = {
    "S_len": ("int", "S系数数量；与S_list长度匹配。"),
    "D_len": ("int", "D系数数量；与D_list长度匹配。默认D不使用这些系数，需自定义D_func才产生依赖。"),
    "P_len": ("int", "仅OOPS-pwO使用；默认P要求为1，自定义P可配置多个系数。"),
    "F_len": ("int", "PS的F系数数量。"),
    "S_list": ("array / None", "S的系数；None初始化为零。QO/pwO有效。"),
    "D_list": ("array / None", "D_func(x,D_list)的参数；None初始化为零。QO/pwO有效，默认D=π−x忽略它。"),
    "P_list": ("array / None", "OOPS-pwO的P_func(η,P_list)参数；默认只有p=P_list[0]。"),
    "F_list": ("array / None", "F_func(α,F_list)参数；PS有效。"),
    "S_func": ("callable / None", "OOPS签名S_func(y,S_list)；LCForm签名S_func(x,y,S_list)。None选默认正弦函数集。"),
    "D_func": ("callable / None", "D_func(x,D_list)，输入x∈[0,π]。OOPS用|η|自动补全偶函数；LCForm折叠η的另一半。"),
    "P_func": ("callable / None", "P_func(η,P_list)在带符号的整个η域上计算，不能先取绝对值。None选默认η*映射。"),
    "F_func": ("callable / None", "F_func(α,F_list)，α∈[0,2π)。None为正弦函数集。"),
    "NFP": ("int", "磁场周期数；应与equilibrium一致。Boozer环向一个场周期为2π/NFP。"),
    "helicity": ("tuple[int,int]", "(M,N)：TO=(1,0)，PO=(0,1)，HO=(1,1)。遵循本版本的映射约定，勿与另一形式的螺旋方向直接等同。"),
    "stell_type": ("str", "'QO'、'pwO'或'PS'，不区分大小写。QO指omnigenity，不是DESC内置OmnigenousField。"),
    "xpoint": ("float / None", "仅pwO必填。OOPS：0<xpoint≤π，η∈[−xpoint,xpoint]；LCForm：0<xpoint<π，η∈[xpoint,2π−xpoint]。单位rad。不检查用户D与xpoint的物理自洽。"),
    "fit_type": ("str", "'1D'固定η采样、仅分解α；'2D'对α和η进行二维分析。只控制目标函数，不改变field mapping。"),
    "boozer": ("Boozer", "现有equilibrium的Boozer对象。iota、NFP和B谱来自该对象，不作为新目标参数传入。"),
    "s": ("float / iterable", "归一化环向磁通s∈[0,1]。代码选择VMEC半网格最近磁面，并去重排序。DESC对应ρ=√s。"),
    "helicity_m": ("int", "映射M；TO=1、PO=0、HO=1。"),
    "helicity_n": ("int", "映射N；TO=0、PO=1、HO=1。"),
    "nphi": ("int", "η方向采样点数；不是Boozer截断阶数。"),
    "nalpha": ("int", "α方向采样点数；采样必须解析保留的傅立叶模。"),
    "mpol": ("int", "本映射目标保留α模m=1,…,mpol−1；不同于Boozer构造时的mpol。"),
    "ntor": ("int", "二维目标η方向模截断；fit_type='1D'中不参与α分解。"),
    "plot": ("bool", "在J()计算时输出demo target与当前equilibrium图；频繁优化可设False。"),
    "plot_filename": ("str", "输出图文件名，可含{si}磁面序号占位符。"),
    "zeta_shift": ("float", "QO/pwO的raw Boozer环向角加性偏移，单位rad，实际参与J()采样，默认0。当前PS分支不使用此参数。"),
    "theta_shift": ("float", "QO/pwO的raw Boozer极向角加性偏移，单位rad，实际参与J()采样，默认0。当前PS分支不使用此参数。"),
    "eq": ("Equilibrium", "DESC平衡对象，iota在目标磁面由eq.compute得到。"),
    "field": ("target object", "上述OmnigenousFieldOOPS或OmnigenousFieldLCForm。"),
    "field_type": ("str", "使用本集合时显式设'oops'或'lcform'，应匹配field的类。默认'desc'是原生DESC形式。"),
    "target": ("array / None", "非对称谱系数的目标；未给target与bounds时设为0。"),
    "bounds": ("tuple / None", "目标残差的上下限；通常使用target=0。"),
    "weight": ("float / array", "目标权重，在DESC目标框架中应用。"),
    "normalize": ("bool", "启用DESC的物理尺度归一化；不重新缩放坐标。"),
    "normalize_target": ("bool", "按框架约定归一化target或bounds。"),
    "loss_function": ("callable / None", "None保留系数残差向量；自定义函数可能改变残差聚合。"),
    "deriv_mode": ("str", "DESC导数模式，auto由框架选择。"),
    "eq_grid": ("Grid / None", "计算平衡Boozer谱的网格，sym=False；本目标取最外磁面。"),
    "field_grid": ("Grid / None", "α/η计算网格，sym=False；pwO在此网格中选子区间，过疏可能无有效点。"),
    "M_booz": ("int / None", "DESC Boozer变换极向截断，默认2*eq.M。"),
    "N_booz": ("int / None", "DESC Boozer变换环向截断，默认2*eq.N。"),
    "M_harmonics": ("int / None", "α方向非对称模截断；默认从field_grid推导。"),
    "N_harmonics": ("int / None", "η方向二维傅立叶截断；1D不使用这一截断。"),
    "eq_fixed": ("bool", "True只优化field；不能与field_fixed同时为True。"),
    "field_fixed": ("bool", "True固定mapping，优化equilibrium；这是固定target边界优化的常用设置。"),
    "name": ("str", "目标显示名。"),
    "jac_chunk_size": ("int / None", "JAX Jacobian分块设置，影响内存与速度。"),
}


def api(path, clsname, archive):
    tree = ast.parse((SRC / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == clsname)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    args = method.args.args[1:]
    defaults = [None]*(len(args)-len(method.args.defaults))+list(method.args.defaults)
    records = []
    for arg, default in zip(args, defaults):
        typ, desc = PARAMS.get(arg.arg, ("见源码", "此原始接口参数按该版本函数签名使用。"))
        records.append(dict(name=arg.arg, default="必填" if default is None else ast.unparse(default), type=typ, description=desc))
    archive.append(dict(source=path, class_name=clsname, line=method.lineno, parameters=records))
    rows = [[f'<code>{e(r["name"])}</code>',f'<code>{e(r["default"])}</code>',e(r["type"]),e(r["description"])] for r in records]
    signature = clsname+'('+', '.join(r['name']+('='+r['default'] if r['default']!='必填' else '') for r in records)+')'
    return '<h2 id="'+clsname+'">'+clsname+'</h2><p>'+source(path, method.lineno)+'</p>'+code(signature)+'<label class="param-tools">筛选参数 <input type="search" class="param-filter" placeholder="名称或功能"></label>'+table(["参数", "默认值", "类型", "含义与适用范围"],rows,"api-table")


FUNCTIONS = '''<h2 id="functions">默认函数与自定义签名</h2>
<p>下式按当前五个源码版本中的 <strong>lyh</strong> 实现记录。未使用的参数是占位，不会自动成为物理约束。</p>'''+code('''OOPS:   S(y) = sum_j S_list[j] * sin((j+1)*y)
LCForm: S(x,y) = x * sum_j S_list[j] * sin((j+1)*y)
Both:   D(x) = pi-x
OOPS pwO: eta_star = P(eta) = eta*(p*abs(eta)-p*pi+1), p=P_list[0]
Both PS: F(alpha) = sum_j F_list[j] * sin((j+1)*alpha)''')+'''<p>默认D没有余弦项，且与D_list无关。自定义D_func才使用D_list的值。OOPS在内部通过x=|η|完成负半域；LCForm用x=min(η mod 2π,2π−η mod 2π)。P直接接收有符号η，F接收全α域。</p>'''+code('''def oops_S(y, S_list):
    a, b = S_list
    return a * xp.sin(y + b * xp.sin(y))

def lc_S(x, y, S_list):
    return x * oops_S(y, S_list)

def distance(x, D_list):
    xpoint = D_list[0]
    return xp.pi * (xp.pi-x) / (xp.pi-xpoint)

# DESC: xp = jax.numpy; SIMSOPT: xp = numpy
# distance is one self-consistent LCForm-pwO example:
# D(xpoint)=pi, D(pi)=0. Supply D_len=1, D_list=[xpoint].''')+'''<p>LCForm的S应对y为奇函数、2π周期，且S(0,y)=0；D在QO中应满足D(0)=π、D(π)=0。pwO应由用户选择与D自洽的xpoint；当前构造器只检查区间，不验证D(xpoint)=π。任意系数不自动保证映射单射、无磁阱分裂或满足完整的omnigenity物理条件。</p>'''

MAPPING = '''<h2 id="mapping">坐标、映射与真实采样</h2><p>α∈[0,2π)。OOPS的全η域为[−π,π]；LCForm为[0,2π]。pwO分别只取[−xpoint,xpoint]和[xpoint,2π−xpoint]。端点是否重复由绘图/谱采样用途决定，坐标本身不重新归一化。</p>'''+table(["方向", "OOPS的y (q=η或η*)", "OOPS raw Boozer (θB,ζB)"],[
    ["TO (1,0)","NFP·(α−q/ι)","(h,α)"], ["PO (0,1)","α−ιq/NFP","(α,h/NFP)"],
    ["HO (1,1)","α+ιq/(ι+NFP)","(α,−(h+α)/NFP)"],
])+code('''OOPS QO/pwO: theta_mid=alpha; h=zeta_mid=q-D(abs(eta))*S(y)
LCForm: theta_eff=alpha
  eta<=pi: zeta_eff=pi-S(eta,alpha+iota_eff*D(eta))-D(eta)
  eta> pi: zeta_eff=pi+S(2*pi-eta,-alpha+iota_eff*D(2*pi-eta))+D(2*pi-eta)
  TO: iota_eff=NFP/iota; (thetaB,zetaB)=(zeta_eff,alpha/NFP)
  PO/HO: iota_eff=iota/((N-iota*M)*NFP)
         (thetaB,zetaB)=(alpha,zeta_eff/(N*NFP)+(M/N)*alpha)
PS (both): theta_mid=alpha; zeta_mid=eta+F(alpha)
  TO: (thetaB,zetaB)=(zeta_mid,alpha/NFP)
  PO: (thetaB,zetaB)=(alpha,zeta_mid/NFP)
  OOPS HO:   (thetaB,zetaB)=(alpha,-(zeta_mid+alpha)/NFP)
  LCForm HO: (thetaB,zetaB)=(alpha, (zeta_mid+alpha)/NFP)''')+'''<p>这里展示的是维护版实际公式，不把PS的HO分支替换成QO的LCForm分支。HO raw Boozer可跨多个场周期；例如LCForm的M=N=1时，α从0走到2π使ζB多出2π。该几何范围不是把数据重新scale进第一个周期的结果。TO、PO和HO的选择在这些实现里主要用于分支；对任意高阶(M,N)不应作超出源码的推广。</p><p>OOPS TO要求非零ι，LCForm TO要求非零ι，LCForm PO/HO要求(N−ιM)NFP非零。DESC在未激活分支中设置了安全分母；这不意味着物理奇点可用于优化。PS不依赖ι。没有源码规则要求在中间坐标中场线必须水平。</p>'''

HARMONICS = '''<h2 id="objective">从平衡到谱残差</h2>
<p>Input：equilibrium的Boozer谱、ι和NFP，以及固定或可优化的mapping系数。Process：把实际(η,α)映射到raw(θB,ζB)，用equilibrium的Boozer傅立叶谱在这些角度上评价|B|，再提取α方向的非零模。Output：非对称模残差向量，交给宿主最小二乘优化器。demo B(η)不参与这个谱残差。</p>'''+code('''B_eq(eta,alpha) = B_Boozer(thetaB(eta,alpha), zetaB(eta,alpha))
1D: c_m(eta_j) = (2/Nalpha)*sum_k B_eq(eta_j,alpha_k)*cos(m*alpha_k)
    s_m(eta_j) = (2/Nalpha)*sum_k B_eq(eta_j,alpha_k)*sin(m*alpha_k)
    residual = concatenate(c_m, s_m), m != 0
2D: retain the Fourier coefficients whose alpha mode is nonzero
Least squares: minimize a weighted sum of residual_i**2''')+'''<p>直接返回系数向量，而不是先对所有非对称系数取算术平均。DESC的1D分支另乘1/√Nη，以减小η点数对总权重的影响；SIMSOPT的1D分支除以该面全网格mean(B)，不含这一η权重。SIMSOPT的2D分支取real(fft2)，保存余弦谱、丢弃虚部并除以B00；它依赖相应对称性假设，不能当作一般非对称场的完整复谱。</p>
<p>pwO子区间没有天然的2π周期。当前DESC的2D实现是在原角变量的子区间节点上对既定双傅立叶基作最小二乘拟合；当前SIMSOPT的2D实现对截断后数组直接fft2，隐含把这段采样当成一个离散周期。这两种数值处理不等价。pwO示例采用fit_type='1D'，η只作为采样点，避免给截断η域强加周期接缝。没有因此修改任何solver源码。</p>
<p>仅压低α非零模不能保证B(η)的高低排序、单调性、镜比或目标demo幅值。达到很小的谱残差后仍需检查实际B(η)、bounce distance及完整磁阱结构。当前SIMSOPT重建只使用Boozer的bmnc余弦谱；需要一般非仿星器对称场时必须单独核对缺失的正弦项。自定义DESC函数需要JAX可微运算；这些callable不随IOAble保存，重新加载时需恢复。</p>'''


def build():
    apis=[]
    version_rows = [
        ["OOPS-DESC-lhq", "开发者 · omnigenity", "完整DESC包快照；两种目标映射和OmnigenityHarmonics"],
        ["OOPS-DESC-lyh", "维护版 · QO/pwO/PS", "4份替换文件；自定义函数与1D/2D"],
        ["OOPS-SIMSOPT-lhq", "开发者 · omnigenity", "MattMappingOmnigenity / PaperMappingOmnigenity"],
        ["OOPS-SIMSOPT-lyh", "维护版 · QO/pwO/PS", "OOPSMappingOmnigenity / LCFormMappingOmnigenity"],
        ["SIMSOPT-lyh-OPTextcur", "VMEC接口", "自由边界external current自由度"],
    ]
    for row, page in zip(version_rows, ["desc-lhq", "desc-lyh", "simsopt-lhq", "simsopt-lyh", "extcur"]):
        row[0] = f'<a href="Source-Code/{page}.html">{row[0]}</a>'
    pages={}
    pages["index.html"]=("OOPS应用手册",'''<p>Omnigenity OPtimization like quasi-Symmetry。这里收录同一研究流程的五个源码版本，说明映射、接口与目标场。-lhq为Hengqian Liu的开发者实现；-lyh为在其基础上扩展的维护版本。</p>'''+table(["源码版本","能力","入口"],version_rows)+'''<h2 id="physics">QO、pwO与PS</h2><p>Omnigenity要求被俘获粒子的第二绝热不变量J在同一磁面内不依赖场线标签；其等|B|的反弹间距须具有相应约束。代码选择器QO表示这一omnigenity目标。pwO允许分段满足对应条件，本集合用η子区间研究目标区域。Pseudo-symmetry (PS)约束等值线拓扑，允许比omnigenity更宽的构型空间，不能单凭PS标签推断J与α无关。</p><p>TO、PO、HO区分等值线闭合方向，不是三套独立的平衡方程。OOPS与LCForm是把这些条件译成坐标映射的两种表示。优化器评价的是实际equilibrium在映射角度上的Boozer谱。B(η)只在target示意图中被指定。</p><h2 id="reading">阅读与数据范围</h2><p>左侧OOPS应用下的四个二级目录对应四个现有版本。维护版页面逐项给出构造器默认值、函数签名、参数激活规则、安装路径及残差接口。extcur页面记录第五个vmec.py接口。算例栏提供54组新生成的target扫描，不声称完成了新的equilibrium优化。</p><p>网站Source-Code目录包含这五份实际源码的公开副本，基线为OOPS-docs提交<code>524dbb2</code>。不下载另一份官方DESC或SIMSOPT替换基线。开发者目录里原有的示例或包内数据保留为源码附带资料，不当作此次新运行的优化算例。</p>'''+REFS)
    for slug, version, host in [("desc-lhq","OOPS-DESC-lhq","DESC"),("simsopt-lhq","OOPS-SIMSOPT-lhq","SIMSOPT")]:
        if host=="DESC":
            body='''<p>开发者提供的DESC源码快照，含<code>OmnigenousFieldOOPS</code>、<code>OmnigenousFieldLCForm</code>与<code>OmnigenityHarmonics</code>。这里按omnigenity能力使用；没有维护版的stell_type或fit_type开关。不要把DESC自带的<code>OmnigenousField</code>与两种研究实现混用。</p>'''+table(["步骤","实际位置"],[
                ["field参数",source(version+"/magnetic_fields/_core.py",3174)], ["mapping与Boozer坐标",source(version+"/compute/_omnigenity.py")],
                ["谱目标",source(version+"/objectives/_omnigenity.py",985)], ["绘图",source(version+"/plotting.py")]])+'''<p>Input为field参数和当前平衡；Process为Boozer谱重建、映射与二维谱分析；Output为非对称模系数向量。使用该版本现有运行环境。LCForm的原接口需要用户提供S_func、D_func，应以本页面链接的构造器签名为准。</p>'''
        else:
            body='''<p>开发者接口<code>MattMappingOmnigenity</code>对应Landreman–Catto形式，<code>PaperMappingOmnigenity</code>对应论文OOPS形式。两者依赖已有Boozer对象，沿equilibrium依赖链取得当前磁场。原文件保留少量pwO试验注释，但没有维护版QO/pwO/PS统一参数接口；不把注释视为已开放的功能。</p>'''+table(["用途","文件"],[["映射与目标",source(version+"/oops_simsopt/mapping.py")],["包入口",source(version+"/oops_simsopt/__init__.py")],["原有开发者脚本",source(version+"/example/PO_Driven.py")]])+'''<p>Matt使用s_func、D_func和Transfer_Class；Paper使用A_dof、B_dof、C_dof。它们是可优化的本地参数并依赖boozer；边界形状自由度属于equilibrium的依赖链。旧接口的傅立叶截断与维护版不应按参数名直接推断为相同数值定义。</p>'''
        body += '<h2>版本使用范围</h2><p>这一页说明开发者原实现；QO/pwO/PS统一接口与参数详表见同宿主的lyh页面。保留源码原有公式和注释，不以文档整理替代源代码变更。</p>'+REFS
        pages[f"Source-Code/{slug}.html"]=(version,body)
    descbody='''<p>此版本是四份替换源码，不是可独立安装的完整DESC发行包。目标field描述|B|等值线映射，不是实验室坐标下的完整矢量磁场。</p>'''+table(["仓库文件","宿主包中的位置"],[[source("OOPS-DESC-lyh/"+f),'<code>'+d+'</code>'] for f,d in [
        ("_core.py","desc/magnetic_fields/_core.py"),("_omnigenity-com.py","desc/compute/_omnigenity.py"),
        ("_omnigenity-obj.py","desc/objectives/_omnigenity.py"),("plotting.py","desc/plotting.py")]])+'''<p>基线为本集合中的DESC源码及其兼容环境；替换后应重启解释器以避免注册表、JIT与旧对象混用。这里不保证与任意官方新版本二进制兼容。</p>'''
    for cls in ["OmnigenousFieldOOPS","OmnigenousFieldLCForm"]:
        descbody+=api("OOPS-DESC-lyh/_core.py",cls,apis)
    descbody+=FUNCTIONS+MAPPING+api("OOPS-DESC-lyh/_omnigenity-obj.py","OmnigenityHarmonics",apis)+HARMONICS
    descbody+='<h2 id="example">调用示例</h2>'+code('''from desc.magnetic_fields import OmnigenousFieldOOPS
from desc.objectives import OmnigenityHarmonics
import jax.numpy as jnp

field = OmnigenousFieldOOPS(
    NFP=eq.NFP, helicity=(0,1), stell_type="pwO",
    xpoint=0.4*jnp.pi, fit_type="1D",
    S_len=1, S_list=jnp.array([0.1]),
    D_len=1, D_list=jnp.array([0.]),
    P_len=1, P_list=jnp.array([-0.6]),
)
objective = OmnigenityHarmonics(eq=eq, field=field,
    field_type="oops", field_fixed=True,
    eq_grid=eq_lcfs_grid, field_grid=field_lcfs_grid,
    M_harmonics=20, N_harmonics=20)
# eq and the two sym=False grids come from your current equilibrium workflow.''')+'''<p>fit_type存储在field中，由OmnigenityHarmonics读取。field_fixed=True固定mapping；eq与field均允许变化时要核对优化变量。绘图使用真实raw Boozer坐标，fieldlines按raw图的范围绘制，不应把经平移的显示窗混入此谱目标。</p>'''+REFS
    pages["Source-Code/desc-lyh.html"]=("OOPS-DESC-lyh · 参数与流程",descbody)
    simbody='''<p>一个mapping.py包含原Matt/Paper接口和两个新增class。合并到兼容SIMSOPT的<code>simsopt/field/mapping.py</code>；根据本机包导出方式显式从该模块导入class，不假定__init__.py已自动导出。NFP、ι和equilibrium谱来自Boozer对象。</p>'''
    for cls in ["OOPSMappingOmnigenity","LCFormMappingOmnigenity"]:
        simbody+=api("OOPS-SIMSOPT-lyh/mapping.py",cls,apis)
    simbody+='''<h2 id="dofs">自由度与多磁面系数</h2><p>QO激活S_list、D_list；OOPS-pwO另激活P_list；PS只激活F_list。SIMSOPT支持shape=(len,), (Ns,len)或展平后的(Ns*len,)；一维长度len会复制到所有s。每个活跃系数注册为<code>S_list(si,ci)</code>一类的本地DOF。映射固定、只优化边界时调用<code>omni.local_fix_all()</code>；equilibrium及其边界的DOF由宿主依赖链管理。</p><p>当前默认D不使用D_list，因此打开它也不会改变默认D。SIMSOPT中zeta_shift、theta_shift为普通属性，不是注册的列表DOF；当前只作用QO/pwO。这一点不同于曾经只为绘图加平移的历史方案。</p>'''+FUNCTIONS+MAPPING+HARMONICS
    simbody+='<h2 id="example">调用示例</h2>'+code('''from simsopt.mhd import Boozer
from simsopt.field.mapping import OOPSMappingOmnigenity
import numpy as np

boozer = Boozer(equil=equil, mpol=64, ntor=64, verbose=False)
omni = OOPSMappingOmnigenity(
    boozer=boozer, s=[1.0], helicity_m=0, helicity_n=1,
    stell_type="pwO", xpoint=0.4*np.pi, fit_type="1D",
    S_len=1, S_list=np.array([0.1]),
    D_len=1, D_list=np.array([0.]),
    P_len=1, P_list=np.array([-0.6]),
    nphi=192, nalpha=192, mpol=30, ntor=30, plot=False,
)
omni.local_fix_all()   # Fixed mapping; equilibrium boundary DOFs remain separate.
residual = omni.J()    # Coefficient vector for least-squares workflows.
cost = omni.total()   # sum(residual**2), if a scalar is explicitly needed.''')+'''<p>plot=True时，当前源码输出3×3布局：前两行依次是target和当前equilibrium在η–α、中间坐标、raw Boozer下的值；第三行中间是equilibrium第一场周期内的完整Boozer图。第一行demo B只用于示意，不规定优化后的镜比。</p>'''+REFS
    pages["Source-Code/simsopt-lyh.html"]=("OOPS-SIMSOPT-lyh · 参数与流程",simbody)
    pages["Source-Code/extcur.html"]=("simsopt优化extcur",'''<p>第五个版本只提供一个VMEC接口脚本：'''+source("SIMSOPT-lyh-OPTextcur/vmec.py")+'''。它把自由边界输入中的extcur数组添加到SIMSOPT参数向量；本仓库没有新附带的线圈优化算例。</p>'''+table(["状态","本地参数向量","默认状态"],[
        ["固定边界","phiedge, curtor, pres_scale","全部固定"],
        ["自由边界","phiedge, curtor, pres_scale, extcur0, extcur1, …","全部固定；用户显式unfix所需电流"]])+'''<h2 id="ipo">Input → Process → Output</h2><p>Input：VMEC输入文件中的LFREEB、EXTCUR及匹配的MGRID外场数据。Process：Vmec.get_dofs读取电流；SIMSOPT修改参数后，Vmec.set_dofs将x[3+i]写回indata.extcur[i]并标记需要重算；run()运行VMEC。Output：VMEC的当前平衡与WOUT，下游目标读该平衡重新评价。</p>'''+code('''equil = Vmec("input.my_free_boundary")
equil.local_fix_all()
equil.unfix("extcur0")
# Only unfix coil circuits that actually exist in the configured MGRID.
# Configure objectives/constraints, then optimize the equilibrium dependency graph.''')+'''<p>extcur0是Python的第0项，对应Fortran输入EXTCUR的第一项。它与等离子体总电流curtor不同；电流的实际物理解释需与MGRID中的电路线圈定义和归一化保持一致。直接修改裸数组与通过SIMSOPT DOF setter修改的缓存失效行为不应混淆。</p><p>这里只扩展参数接口，没有自动设定电流上下界、代价函数或线圈工程限制。需要匹配VMEC/SIMSOPT运行环境与可运行的input文件；从WOUT加载的对象按接口约定只读，不应据此声称可以反向优化原电流输入。</p>'''+table(["源码环节","链接"],[["DOF注册",source("SIMSOPT-lyh-OPTextcur/vmec.py",373)],["get_dofs / set_dofs",source("SIMSOPT-lyh-OPTextcur/vmec.py",453)]])+'''<p>该脚本的替换位置是兼容SIMSOPT包中的<code>simsopt/mhd/vmec.py</code>。本手册只说明当前接口能力，未运行新的free-boundary equilibrium或电流优化。</p>''')
    manifest=json.loads((ROOT/"Target-scan/manifest.json").read_text())
    gallery='''<p>54组lyh维护版target：两种映射形式 × QO/pwO/PS × TO/PO/HO × 三个振幅。NFP=3、ι=0.7，129×129点，绘图包含两个端点。每图三列始终是η–α、中间坐标、raw Boozer；不平移、不取模、不scale、不周期复制。</p><p>每组调用归档SIMSOPT数值方法，并与归档DESC对应数值函数逐点核对；不调用equilibrium求解器。图中的B/Bref为demo值，OOPS用1−0.25cosη，LCForm用1+0.25cosη。颜色高低与实际源码demo保持一致。</p><div class="filters">'''
    for field,label,options in [("formulation","映射",["OOPS","LCForm"]),("stell_type","位型",["QO","pwO","PS"]),("topology","闭合方向",["TO","PO","HO"])]:
        gallery+='<label>'+label+'<select data-filter="'+field+'"><option value="">全部</option>'+''.join('<option>'+x+'</option>' for x in options)+'</select></label>'
    gallery+='</div><p id="gallery-count" role="status"></p><p><a href="manifest.json">完整参数清单 JSON</a> · <a href="scan.csv">扫参表 CSV</a> · <a href="generate_targets.py">生成脚本</a></p><div id="gallery">'
    for r in manifest["cases"]:
        caption=f'{r["formulation"]} · {r["stell_type"]} · {r["topology"]} · 振幅 {r["amplitude"]:g}'
        gallery+='<figure '+ ' '.join('data-'+k+'="'+str(r[k])+'"' for k in ["formulation","stell_type","topology"])+f' id="{r["id"]}"><figcaption>{caption}</figcaption><a href="{r["figure"]}"><img loading="lazy" width="1890" height="553" src="{r["figure"]}" alt="{caption}：三个真实坐标系下的target等值线"></a><p><a href="{r["figure"]}">原图</a> · <a href="{r["data"]}">坐标与demo B数组 NPZ</a></p></figure>'
    gallery+='</div>'
    pages["Target-scan/index.html"]=("Target扫参与图集",gallery)
    maximum=max(r["max_desc_simsopt_abs_error"] for r in manifest["cases"])
    pages["Target-scan/reproduce.html"]=("复现与数值核验",'''<p>所有计算在指定的远程<code>/root/autodl-tmp/LYH-OOPS/</code>下完成。此处的target扫描没有载入真实equilibrium，因此ι=0.7为展示参数。实际优化会从当前equilibrium计算ι，不能拿固定展示值代替。</p>'''+table(["项","设置或实测值"],[
        ["生成组数",54],["网格","129×129；endpoint=True，仅用于contour展示"],
        ["谱采样","实际优化仍用源码中的endpoint=False或宿主网格；不复制绘图端点进入FFT"],
        ["DESC / SIMSOPT对应映射的最大坐标绝对差",f'{maximum:.4g} rad'],
        ["源码执行方式","AST只提取已归档的纯数值方法；NumPy求值。不冒充完整DESC/SIMSOPT集成测试"],
        ["运行环境",f'Python {manifest["python"]}, NumPy {manifest["numpy"]}, Matplotlib {manifest["matplotlib"]}'],
    ])+'''<h2 id="settings">参数选择与区间</h2><p>QO/pwO的S振幅按TO=(0.01,0.025,0.04)、PO=(0.1,0.2,0.3)、HO=(0.06,0.12,0.18)扫描，均使用对应默认S。PS的F振幅为(0.1,0.25,0.4)。OOPS-pwO选xpoint=0.4π、p=−0.6、默认D；LCForm-pwO选xpoint=0.35π并使用自定义D=π(π−x)/(π−xpoint)，保证D(xpoint)=π和D(π)=0。</p><p>端点取全是为了闭合绘图数据，不是补画遗漏物理区域。pwO仅绘制指定η子区间；raw Boozer的留白、跨周期或斜带按原mapping保留。此核验确认两份数值公式在这些采样点上一致，不证明所有输入都保证全局可逆或完整物理omnigenity。</p><h2 id="run">复现命令</h2>'''+code('''# From the OOPS-websites repository root, in a Python environment with NumPy/Matplotlib:
python Target-scan/generate_targets.py
python Source-Code/tools/build_site.py
python Source-Code/tools/check_site.py
python -m http.server 8000
# Open http://localhost:8000/''')+'''<p>每个NPZ保存eta、alpha、theta_mid、zeta_mid、theta_B、zeta_B和B_demo，全部按实际映射值保存。manifest.json记录每组区间、系数、坐标范围与DESC/SIMSOPT误差。源文件的SHA-256与参数签名另见<a href="../Source-Code/source-manifest.json">源码清单</a>及<a href="../Source-Code/api.json">API清单</a>。生成器使用项目内公开源码副本即可重跑，不需要访问私有仓库。</p>''')
    pages["Source-Code/search.html"]=("站内搜索",'''<form class="book-query"><label for="search-input">搜索公式、参数、class与算例</label><input id="search-input" name="q" type="search" autofocus><button type="submit">搜索</button></form><p id="book-count" role="status"></p><ol id="book-matches"></ol>''')
    search=[]
    for path,(title,body) in pages.items():
        search.append({"url":path,"title":title,"text":html.unescape(re.sub('<[^>]+>',' ',body))})
        toc=''
        for label,dest,children in NAV:
            toc+='<section><h2><a href="'+href(path,dest)+'">'+label+'</a></h2><ul>'
            for text,destination in children:
                toc+='<li><a href="'+href(path,destination)+'"'+(' aria-current="page"' if destination==path else '')+'>'+text+'</a></li>'
            toc+='</ul></section>'
        prefix=href(path,"Source-Code/assets/")+"/"
        document=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="OOPS五个源码版本的接口、映射与target扫描手册"><title>{title} · OOPS手册</title><link rel="stylesheet" href="{prefix}book.css"><link rel="stylesheet" href="{prefix}manual.css"><link rel="stylesheet" href="{prefix}site.css"><script defer src="{prefix}site.js"></script></head><body data-root="{href(path,'index.html').removesuffix('index.html')}"><a class="book-skip" href="#content">跳至正文</a><aside class="book-rail"><div class="book-head"><a class="book-brand" href="{href(path,'index.html')}"><span>OOPS<small>应用与target手册</small></span></a><form class="book-find" action="{href(path,'Source-Code/search.html')}"><input type="search" name="q" aria-label="搜索全站" placeholder="搜索全站" required></form></div><nav class="book-toc" aria-label="全站目录">{toc}</nav></aside><div class="book-pane"><div class="book-crumb"><a href="{href(path,'index.html')}">OOPS</a> / {title}</div><main id="content" class="book-document" tabindex="-1"><h1>{title}</h1>{body}<footer>源码基线 {BASELINE} · <a href="https://github.com/Yihui-L/OOPS-websites">公开源码与复现</a> · <a href="{href(path,'Source-Code/SOURCE_VERSION.md')}">版本来源</a></footer></main></div></body></html>'''
        (ROOT/path).write_text(document)
    (SRC/"assets/search-index.json").write_text(json.dumps(search,ensure_ascii=False))
    (SRC/"api.json").write_text(json.dumps(apis,ensure_ascii=False,indent=2)+"\n")
    records=[]
    for version in VERSIONS:
        for p in sorted((SRC/version).rglob("*")):
            if p.is_file():
                records.append({"path":p.relative_to(SRC).as_posix(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size})
    (SRC/"source-manifest.json").write_text(json.dumps({"repository":"Yihui-L/OOPS-docs","source_commit":BASELINE,"files":records},indent=2)+"\n")
    (SRC/"SOURCE_VERSION.md").write_text(f'''# Source baseline

Five source versions copied from Yihui-L/OOPS-docs commit `{BASELINE}` on 2026-12-08.
No official DESC or SIMSOPT source was downloaded to replace these versions.

Python caches, macOS metadata and editor swap files are excluded. Every included source/data file is byte-preserved; see source-manifest.json for SHA-256. The original developer sample files remain archived, but are not new equilibrium runs reported by this website.

The source folders are public copies as required by the project repository standard. Original copyright headers are retained; no new blanket license is asserted. Font licenses are in assets/fonts/LICENSES.txt.

API tables are extracted from actual Python AST signatures. Source formulas and target plots describe the supplied current code, including documented implementation limitations. These source files are not modified by the website build.
''')
    print(json.dumps({"pages":len(pages),"classes":len(apis),"source_files":len(records)}))


if __name__=="__main__":
    build()

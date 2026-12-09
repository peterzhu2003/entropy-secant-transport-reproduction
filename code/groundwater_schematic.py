"""Editable TikZ artwork: conceptual groundwater transport, in two languages."""
from pathlib import Path
import subprocess
import shutil
import fitz

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'code'/'results'
BUILD = ROOT/'code'/'build'
MAN = ROOT/'manuscript'

LABELS = {
    'en': dict(a='(a) Transport in a saturated aquifer', b='(b) Pore-scale processes',
               note='Conceptual; not to scale', source=r'Solute source $f$',
               surface='Land surface', over='Overburden', water='Water table',
               flow=r'Groundwater flow, $\mathbf q$', plume='Dissolved solute plume',
               tensor=r'Anisotropic spreading, $D$', aquifer='Saturated porous medium',
               base='Low-permeability base', dissolved=r'Dissolved solute, $c$',
               grain=r'Mineral\\grain', sorbed='Sorbed solute',
               equilibrium=r'Equilibrium\\exchange', removal=r'Reaction\\removal',
               storage='Storage', flux='Transport flux'),
    'zh': dict(a='(a) 饱和含水层中的溶质迁移', b='(b) 孔隙尺度过程',
               note='概念示意，非按比例', source=r'溶质源项 $f$',
               surface='地表', over='覆盖层', water='地下水位',
               flow=r'地下水流动 $\mathbf q$', plume='溶解态溶质羽',
               tensor=r'各向异性展宽 $D$', aquifer='饱和多孔介质',
               base='低渗透基底', dissolved=r'溶解态溶质 $c$',
               grain=r'矿物\\颗粒', sorbed='吸附态溶质',
               equilibrium='平衡吸附／解吸', removal='反应去除',
               storage='总储量', flux='输运通量'),
}

ART = r'''
\documentclass[tikz,border=5pt]{standalone}
\usepackage[UTF8,fontset=windows]{ctex}
\usepackage{amsmath,bm}
\usetikzlibrary{arrows.meta,patterns,calc}
\setmainfont{Arial}
\setsansfont{Arial}
\setCJKsansfont{Microsoft YaHei}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{waterblue}{HTML}{E6F3F4}
\definecolor{flowblue}{HTML}{267A90}
\definecolor{earth}{HTML}{F3EBDD}
\definecolor{rock}{HTML}{CBC7BF}
\definecolor{ink}{HTML}{243B4A}
\definecolor{solute}{HTML}{D67556}
\definecolor{spread}{HTML}{7972A6}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,font=\small,text=ink,
    flow/.style={-{Stealth[length=2.4mm]},flowblue,line width=1pt},
    leader/.style={ink!65,line width=.55pt},
    chemical/.style={-{Stealth[length=2mm]},solute,line width=.9pt}]
\path[use as bounding box] (-.05,.02) rectangle (16.35,8.12);
\node[anchor=west,font=\bfseries] at (.15,7.86) {@@a@@};
\node[anchor=east,font=\scriptsize,text=ink!55] at (10.45,7.86) {@@note@@};
\node[anchor=west,font=\bfseries] at (11.05,7.86) {@@b@@};

% Perspective faces give the cross-section depth, without implying a 3D solve.
\path[fill=ink!5,rounded corners=2mm] (.35,1.39)--(10.65,1.39)--(11.05,1.98)--(.75,1.98)--cycle;
\path[top color=earth!70,bottom color=earth!40,draw=ink!15,line width=.5pt]
  (.2,6.75)..controls (1,6.6) and (2.2,6.85)..(3.6,6.65)
  ..controls (5.7,6.45) and (7.5,6.75)..(10.4,6.55)
  --(10.85,7.0)..controls (7.95,7.2) and (6.15,6.9)..(4.05,7.1)
  ..controls (2.65,7.3) and (1.45,7.05)..(.65,7.2)--cycle;
\path[fill=earth!75,draw=ink!18,line width=.5pt]
  (10.4,5.18)--(10.85,5.63)--(10.85,7.0)--(10.4,6.55)--cycle;
\path[fill=flowblue!17,draw=flowblue!25,line width=.5pt]
  (10.4,2)--(10.85,2.45)--(10.85,5.63)--(10.4,5.18)--cycle;
\path[fill=rock!95,draw=ink!25,line width=.5pt]
  (10.4,1.52)--(10.85,1.97)--(10.85,2.45)--(10.4,2)--cycle;
% Geological context. Only saturated transport is represented by the PDE.
\path[fill=earth] (.2,2) -- (10.4,2) -- (10.4,6.55)
    .. controls (7.5,6.75) and (5.7,6.45) .. (3.6,6.65)
    .. controls (2.2,6.85) and (1,6.6) .. (.2,6.75) -- cycle;
\path[top color=waterblue!65,bottom color=flowblue!16] (.2,2) -- (10.4,2) -- (10.4,5.18)
    .. controls (7.3,5.28) and (3.4,5.52) .. (.2,5.64) -- cycle;
% Subtle sediment grains are illustrative texture, not a numerical grid.
\begin{scope}
\clip (.2,2) -- (10.4,2) -- (10.4,5.18)
 ..controls (7.3,5.28) and (3.4,5.52)..(.2,5.64)--cycle;
\pgfmathsetseed{31}
\foreach \i in {1,...,115}{
 \pgfmathsetmacro{\gx}{.3+10*rnd}
 \pgfmathsetmacro{\gy}{2.1+3.5*rnd}
 \pgfmathsetmacro{\gr}{.025+.025*rnd}
 \path[fill=flowblue!18,opacity=.48] (\gx,\gy) ellipse[x radius=\gr cm,y radius=.017cm];
}
\end{scope}
\path[fill=rock] (.2,1.52) rectangle (10.4,2);
\path[pattern=north east lines,pattern color=ink!12] (.2,1.52) rectangle (10.4,2);
\draw[ink!65,line width=.8pt] (.2,2)--(10.4,2);
\draw[ink!65,line width=.8pt] (.2,6.75)
    .. controls (1,6.6) and (2.2,6.85) .. (3.6,6.65)
    .. controls (5.7,6.45) and (7.5,6.75) .. (10.4,6.55);
\draw[flowblue!75,line width=.9pt,dash pattern=on 4pt off 2pt]
    (.2,5.64).. controls (3.4,5.52) and (7.3,5.28)..(10.4,5.18);
\node[font=\footnotesize] at (8.65,6.83) {@@surface@@};
\node[font=\footnotesize,text=ink!70] at (8.7,6.15) {@@over@@};
\node[font=\footnotesize,fill=earth,inner sep=2pt] (wt) at (6.7,5.85) {@@water@@};
\draw[leader] (wt.south)--(6.9,5.40);
\node[font=\footnotesize] at (5.3,1.76) {@@base@@};

% Qualitative plume envelopes; they are not a simulated concentration field.
\path[left color=solute!35,right color=solute!5,shading angle=0] (2.15,4.38)
 .. controls (3.5,5.03) and (7.7,5.1)..(10.1,4.15)
 .. controls (9.1,2.85) and (5.4,2.63)..(2.8,3.64)
 .. controls (2.2,3.86) and (1.95,4.16)..cycle;
\path[left color=solute!55,right color=solute!12,shading angle=0] (2.10,4.35)
 .. controls (3.7,4.9) and (6.1,4.8)..(8.55,4.16)
 .. controls (7.1,3.34) and (4.5,3.2)..(2.7,3.82)
 .. controls (2.3,3.95) and (2.0,4.13)..cycle;
\path[left color=solute!75,right color=solute!23,shading angle=0] (2.05,4.30)
 .. controls (3.0,4.67) and (4.25,4.48)..(5.7,4.20)
 .. controls (4.45,3.75) and (3.1,3.63)..(2.50,3.95)
 .. controls (2.2,4.0) and (2.0,4.15)..cycle;
\path[fill=solute!75] (2.13,4.24) ellipse[x radius=.35,y radius=.20];
\foreach \x/\y/\r in {2.55/4.26/.042,2.85/4.07/.035,3.2/4.30/.042,3.5/4.08/.034,3.9/3.99/.03,4.35/4.23/.032,4.9/4.08/.03,5.65/3.88/.028,6.2/4.12/.026,7.05/3.94/.024,7.75/3.71/.021}
 \fill[solute!85] (\x,\y) circle[radius=\r];
\node[font=\footnotesize,fill=white,fill opacity=.65,text opacity=1,rounded corners=1mm,inner sep=2pt]
 at (6.1,4.66) {@@plume@@};

% Source screen enters the saturated layer; unsaturated flow is not modeled.
\draw[fill=white,draw=ink!65,line width=.8pt] (1.91,4.22) rectangle (2.14,7.12);
\path[fill=ink!10] (2.08,4.22) rectangle (2.14,7.12);
\draw[fill=ink!15,draw=ink!65,line width=.7pt,rounded corners=.5pt] (1.77,7.06) rectangle (2.28,7.17);
\foreach \y in {4.27,4.36,4.45,4.54}{\draw[solute,line width=1pt] (1.90,\y)--(2.15,\y);}
\draw[chemical] (2.025,6.7)--(2.025,4.69);
\node[anchor=west,font=\footnotesize] at (2.50,7.22) {@@source@@};
\draw[leader] (2.48,7.16)--(2.16,7.04);

\draw[flow] (.70,4.90)--(1.60,4.90);
\draw[flow] (3.0,5.02)--(4.6,5.02);
\draw[flow] (6.85,4.94)--(8.55,4.94);
\node[font=\footnotesize,fill=white,fill opacity=.86,text opacity=1,inner sep=2pt]
  at (4.9,5.42) {@@flow@@};
\draw[flow] (.8,2.40)--(2.5,2.40);
\draw[flow] (7.80,2.40)--(9.6,2.40);
\node[font=\footnotesize,text=flowblue] at (3.0,2.88) {@@aquifer@@};

% Directional spread is a qualitative tensor-process glyph.
\draw[spread,line width=.75pt,rotate around={22:(6.7,3.45)}]
    (6.7,3.45) ellipse[x radius=.62,y radius=.24];
\draw[<->,spread,line width=.7pt,>=Stealth] (6.10,3.20)--(7.30,3.70);
\draw[<->,spread,line width=.7pt,>=Stealth] (6.60,3.67)--(6.80,3.23);
\node[font=\footnotesize,text=spread] at (6.25,2.78) {@@tensor@@};

% Pore-scale inset, with dissolved and sorbed species distinguished by color.
\draw[draw=ink!15,fill=waterblue!18,rounded corners=3mm] (11.0,1.52) rectangle (16.15,7.35);
\draw[ink!55,dashed,line width=.6pt] (8.9,3.7) rectangle (9.35,4.15);
\draw[-{Stealth[length=2mm]},ink!40,dashed,line width=.6pt] (9.35,3.93)--(10.98,4.55);
\path[fill=solute!5,rounded corners=1.5mm] (11.25,2.05) rectangle (13.85,3.78);
\path[fill=ink!3,rounded corners=1.5mm] (14.05,2.05) rectangle (15.9,3.78);
\node[font=\footnotesize,anchor=west,text=flowblue] at (11.40,6.89) {@@dissolved@@};
\foreach \p in {(11.65,6.2),(12.2,5.8),(14.8,6.1),(15.5,6.25),(11.8,4.0),(14.95,4.4),(11.65,5.1)}
    \fill[flowblue] \p circle[radius=.065];
\path[top color=earth!35,bottom color=rock!90,shading angle=35,draw=ink!35,line width=.8pt] (13.35,4.85) circle[radius=.88];
\node[align=center,font=\footnotesize] at (13.35,4.9) {@@grain@@};
\foreach \angle in {15,65,115,170,225,270,310}
    \fill[solute] ($(13.35,4.85)+(\angle:.88)$) circle[radius=.065];
\node[font=\footnotesize,anchor=west,text=solute] at (14.18,5.65) {@@sorbed@@};
\draw[leader] (14.3,5.48)--(13.95,5.48);
\draw[<->,>=Stealth,solute,line width=.9pt] (11.92,4.05) to[bend right=15] (12.60,4.20);
\node[align=center,font=\footnotesize,text=solute] at (12.55,3.50) {@@equilibrium@@};
\node[font=\small,text=solute] at (12.55,2.90) {$s=Kc^\alpha$};
\draw[-{Stealth[length=2mm]},ink!55,dashed,line width=.85pt] (14.95,4.25)--(15.05,3.4);
\draw[ink!25,line width=.6pt] (15.05,3.15) circle[radius=.065];
\node[font=\small] at (15.55,4.04) {$\lambda c$};
\node[align=center,font=\footnotesize] at (14.98,2.55) {@@removal@@};

% Same normalized transport law as the manuscript's reactive extension.
\path[fill=ink!4,rounded corners=1.5mm] (.2,.10) rectangle (16.15,1.13);
\node at (4.10,.68) {@@storage@@: $b(c)=c+Kc^\alpha$};
\node at (11.25,.68) {@@flux@@: $J=\mathbf q c-D\nabla c$};
\node[font=\small] at (8.15,.28) {$\partial_t b(c)+\nabla\cdot J+\lambda c=f$};
\end{tikzpicture}
\end{document}
'''

def render():
    engine=shutil.which('xelatex') or 'D:/texlive/2025/bin/windows/xelatex.exe'
    for language,labels in LABELS.items():
        source=ART
        for key,value in labels.items():
            source=source.replace('@@'+key+'@@',value)
        assert '@@' not in source
        name=f'Groundwater_transport_{language}'
        tex=OUT/(name+'.tex');tex.write_text(source,encoding='utf-8')
        result=subprocess.run([engine,'-interaction=nonstopmode','-halt-on-error',
              '-output-directory='+str(BUILD),str(tex)],cwd=ROOT,capture_output=True)
        (BUILD/(name+'_compile.txt')).write_bytes(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(f'Schematic compilation failed: {BUILD/name}')
        pdf=OUT/(name+'.pdf');shutil.copy2(BUILD/pdf.name,pdf)
        with fitz.open(pdf) as doc:
            doc[0].get_pixmap(matrix=fitz.Matrix(3,3)).save(OUT/(name+'.png'))
            (OUT/(name+'.svg')).write_text(doc[0].get_svg_image(),encoding='utf-8')
        for extension in ['pdf','png','svg']:
            shutil.copy2(OUT/(name+'.'+extension),MAN/(name+'.'+extension))
        print('Rendered',name,flush=True)

if __name__=='__main__':
    render()

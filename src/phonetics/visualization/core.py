"""Strict, versioned project visualization primitives."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import copy, json, math, os, re, shutil, tomllib
from pathlib import Path
from typing import Any
import numpy as np
ROOT=Path(__file__).resolve().parent; STYLE_PATH=ROOT/"style.toml"; REGISTRY_PATH=ROOT/"registry.toml"; MM_PER_INCH=25.4
DISTANCE_COLORS = ("#F8F5FC", "#C7B8E6", "#50346F")
COMPONENT_FILLS = {"initial": DISTANCE_COLORS[1], "final": "#F8B89E", "tone": "#D5697F"}
class VisualizationError(ValueError): """An actionable protocol violation."""
STYLE_KEYS={"content":{"titles","panel_letters","annotations","tables","axis_labels"},"schema":{"version"},"font":{"family","axis_label_pt","tick_pt","legend_pt","panel_heading_pt","panel_letter_pt","annotation_pt","normal_weight","panel_letter_weight"},"color":{"background","foreground","secondary","tertiary","quaternary"},"line":{"data_pt","axes_pt","reference_pt","interval_pt","caps_pt"},"marker":{"size_pt","edge_pt","face","markevery_target"},"layout":{"panel_width_mm","colorbar_width_mm","colorbar_gap_mm","single_width_mm","multi_width_mm","panel_aspect","left_mm","right_mm","bottom_mm","top_mm","hgap_mm","vgap_mm","legend_row_mm","legend_gap_mm","default_columns"},"axes":{"grid","minor_ticks","tick_direction","major_length_pt","major_width_pt","major_pad_pt","major_target","panel_label_x_mm","panel_label_y_mm"},"legend":{"max_per_row","handle_length_em","column_spacing_em","location"},"histogram":{"density","fill","bootstrap_bins"},"export":{"formats","dpi","transparent","overwrite"},"backend":{"rcparams"}}
FIGURE_KEYS={"status","kind","name","xlabel","ylabel","series","order","scale","bin_rule","bins","density","columns","xlim","ylim","edges_start","edges_stop","edges_count","colorbar_label","color_scale_group","colormap"};SEMANTIC_KEYS={"label","color","linestyle","marker"};ALLOWED_RCPARAMS={"pdf.fonttype","ps.fonttype","svg.fonttype"}
STYLE_KEYS['decoration']={'grid','grid_color','grid_alpha','grid_width_pt','panel_background','panel_alpha',
 'legend_background','legend_alpha','legend_edge','legend_edge_pt','legend_shadow_alpha','legend_shadow_offset_pt'}
def _read(p):raw=Path(p).read_bytes();return tomllib.loads(raw.decode()),raw
def _unknown(d,a,w):
 e=set(d)-a
 if e:raise VisualizationError(f"Unknown key(s) in {w}: {', '.join(sorted(e))}")
def _positive(v,n):
 if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:raise VisualizationError(f"{n} must be finite and positive")

def resolve_style(base, overrides):
 """Resolve one invocation-wide style without changing its source files."""
 result=copy.deepcopy(base)
 if not isinstance(overrides,dict):raise VisualizationError("style overrides must be a mapping")
 _unknown(overrides,{"font_scale","panel_width_mm","panel_aspect","font","line","marker","layout","legend","axes","content"},"style overrides")
 allowed={
  "font":{"axis_label_pt","tick_pt","legend_pt","annotation_pt","panel_heading_pt","panel_letter_pt","panel_letter_weight"},
  "line":set(base["line"]),
  "marker":{"size_pt","edge_pt"},
  "layout":{"left_mm","right_mm","bottom_mm","top_mm","legend_row_mm","legend_gap_mm","colorbar_width_mm","colorbar_gap_mm"},
  "legend":{"max_per_row","handle_length_em","column_spacing_em"},
  "axes":{"major_length_pt","major_width_pt","major_pad_pt","major_target"},
  "content":{"axis_labels","annotations"},
 }
 for section,keys in allowed.items():
  values=overrides.get(section,{})
  if not isinstance(values,dict):raise VisualizationError(f"style.{section} must be a mapping")
  _unknown(values,keys,f"style.{section}")
  for key,value in values.items():
   if section=="content":
    if not isinstance(value,bool):raise VisualizationError(f"style.content.{key} must be boolean")
   elif section=='font' and key=='panel_letter_weight':
    if value!='bold':raise VisualizationError('Panel letters require bold weight')
   else:
    _positive(value,f"style.{section}.{key}")
    if key in {"max_per_row","major_target"} and not isinstance(value,int):raise VisualizationError(f"{key} must be an integer")
   result[section][key]=value
 for key in ("panel_width_mm","panel_aspect"):
  if key in overrides:
   _positive(overrides[key],f"style.{key}");result["layout"][key]=overrides[key]
 scale=overrides.get("font_scale",1.)
 _positive(scale,"style.font_scale")
 for key in result["font"]:
  if key.endswith("_pt"):result["font"][key]*=scale
 return result

def apply_content(fig,p):
 """Keep scientific axes and legends; omit publication prose and tables."""
 c=p.style["content"]
 if not c["titles"]:
  for text in fig.texts:text.set_visible(False)
 for ax in fig.axes:
  if not c["titles"]:
   for location in ("left","center","right"):ax.set_title("",loc=location)
  if not c["annotations"]:
   for text in ax.texts:text.set_visible(False)
  if not c["tables"]:
   for table in ax.tables:table.set_visible(False)
  if not c["axis_labels"]:ax.set(xlabel="",ylabel="")

def fit_atomic_content(fig,p):
 """Grow canvas margins from rendered decorations, preserving panel size."""
 apply_decoration(fig,p)
 apply_content(fig,p)
 padding=2*fig.dpi/72
 for _ in range(3):
  fig.canvas.draw();renderer=fig.canvas.get_renderer()
  width,height=fig.get_size_inches()*fig.dpi
  boxes=[ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
  boxes.extend(legend.get_window_extent(renderer) for legend in fig.legends if legend.get_visible())
  boxes=[box for box in boxes if box is not None and np.isfinite(box.extents).all()]
  if not boxes:return
  left=max(0,padding-min(box.x0 for box in boxes));right=max(0,max(box.x1 for box in boxes)+padding-width)
  bottom=max(0,padding-min(box.y0 for box in boxes));top=max(0,max(box.y1 for box in boxes)+padding-height)
  if max(left,right,bottom,top)<.5:return
  positions=[ax.get_window_extent(renderer).frozen() for ax in fig.axes]
  new_width,new_height=width+left+right,height+bottom+top
  fig.set_size_inches(new_width/fig.dpi,new_height/fig.dpi,forward=False)
  for ax,box in zip(fig.axes,positions):
   ax.set_position([(box.x0+left)/new_width,(box.y0+bottom)/new_height,box.width/new_width,box.height/new_height])
 # The ordinary export clipping check remains the final authority.

def apply_decoration(fig,p):
 """Composite decorative alpha onto solid backgrounds for vector EPS parity."""
 from matplotlib.colors import to_rgb
 import matplotlib.patheffects as effects
 d=p.style['decoration'];background=p.style['color']['background']
 def blend(color,base,alpha):
  return tuple(alpha*np.asarray(to_rgb(color))+(1-alpha)*np.asarray(to_rgb(base)))
 panel=blend(d['panel_background'],background,d['panel_alpha'])
 for ax in fig.axes:
  if ax.get_label()=='<colorbar>':continue
  ax.set_facecolor(panel);ax.set_axisbelow(True)
  if d['grid'] and ax.has_data():
   ax.grid(True,which='major',color=blend(d['grid_color'],panel,d['grid_alpha']),alpha=1.,linewidth=d['grid_width_pt'])
 legends=list(fig.legends)+[ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
 for legend in legends:
  legend.set_frame_on(True);frame=legend.get_frame()
  base=panel if legend.axes is not None else background
  face=blend(d['legend_background'],base,d['legend_alpha'])
  frame.set_facecolor(face);frame.set_edgecolor(blend(d['legend_edge'],base,d['legend_alpha']));frame.set_alpha(1.)
  frame.set_linewidth(d['legend_edge_pt']);frame.set_boxstyle('round,pad=0.25,rounding_size=0.15')
  shadow=blend(tuple(.9*np.asarray(face)),base,d['legend_shadow_alpha'])
  offset=d['legend_shadow_offset_pt']
  frame.set_path_effects([effects.SimplePatchShadow(offset=(offset,-offset),shadow_rgbFace=shadow,alpha=1.),effects.Normal()])

def atomic_layout(p,*,projection="rectilinear",legend_rows=0,colorbar=False,row_labels=(),polar_labels=(),rotated_labels=(),minimum_height_mm=None):
 """Create one panel in physical units, with optional legend/colorbar space."""
 import matplotlib.pyplot as plt
 from matplotlib.ticker import MaxNLocator
 if projection not in {"rectilinear","polar","map"}:raise VisualizationError("Unsupported atomic projection")
 if isinstance(legend_rows,bool) or not isinstance(legend_rows,int) or legend_rows<0:raise VisualizationError("legend_rows must be a nonnegative integer")
 if not isinstance(colorbar,bool):raise VisualizationError("colorbar must be boolean")
 l=dict(p.style["layout"]);a=p.style["axes"];pw=l["panel_width_mm"]
 if row_labels or polar_labels or rotated_labels:
  from matplotlib.font_manager import FontProperties
  from matplotlib.textpath import TextPath
  font=FontProperties(family=p.style["font"]["family"],size=p.style["font"]["tick_pt"])
  def text_width(labels):
   return max((TextPath((0,0),line,prop=font).get_extents().width for label in labels for line in str(label).splitlines() if line),default=0)*MM_PER_INCH/72
  if row_labels:l["left_mm"]=max(l["left_mm"],text_width(row_labels)+8)
  if polar_labels:
   allowance=text_width(polar_labels)+8
   l["left_mm"]=max(l["left_mm"],allowance);l["right_mm"]=max(l["right_mm"],allowance)
   vertical=3*p.style["font"]["tick_pt"]*MM_PER_INCH/72+6
   l["bottom_mm"]=max(l["bottom_mm"],vertical);l["top_mm"]=max(l["top_mm"],vertical)
  if rotated_labels:
   allowance=text_width(rotated_labels)/math.sqrt(2)+3*p.style["font"]["tick_pt"]*MM_PER_INCH/72+6
   l["bottom_mm"]=max(l["bottom_mm"],allowance)
 ph=pw if projection in {"polar","map"} else pw/l["panel_aspect"]
 if minimum_height_mm is not None:
  _positive(minimum_height_mm,"minimum_height_mm");ph=max(ph,minimum_height_mm)
 leg=legend_rows*l["legend_row_mm"]+(l["legend_gap_mm"] if legend_rows else 0)
 # Reserve the same text allowance as the left axis, beyond the colorbar.
 extra=l["colorbar_gap_mm"]+l["colorbar_width_mm"]+l["left_mm"] if colorbar else 0
 width=l["left_mm"]+pw+extra+l["right_mm"]
 height=l["bottom_mm"]+ph+l["top_mm"]+leg
 fig=plt.figure(figsize=(width/MM_PER_INCH,height/MM_PER_INCH))
 ax=fig.add_axes([l["left_mm"]/width,l["bottom_mm"]/height,pw/width,ph/height],projection="polar" if projection=="polar" else None)
 ax.tick_params(direction="in",length=a["major_length_pt"],width=a["major_width_pt"],pad=a["major_pad_pt"])
 ax.minorticks_off();ax.grid(False)
 if projection!="polar":
  ax.xaxis.set_major_locator(MaxNLocator(a["major_target"]));ax.yaxis.set_major_locator(MaxNLocator(a["major_target"]))
 cax=fig.add_axes([(l["left_mm"]+pw+l["colorbar_gap_mm"])/width,l["bottom_mm"]/height,l["colorbar_width_mm"]/width,ph/height]) if colorbar else None
 return fig,ax,cax

@dataclass(frozen=True)
class Protocol:
 style:dict[str,Any];registry:dict[str,Any];style_hash:str;registry_hash:str;style_path:Path;registry_path:Path;style_overrides:dict[str,Any]
 def figure(self,fid):
  try:return self.registry["figures"][fid]
  except KeyError as e:raise VisualizationError(f"Unknown figure ID: {fid}") from e
def load_protocol(style_path=STYLE_PATH,registry_path=REGISTRY_PATH,*,style_overrides=None):
 sp=Path(style_path).resolve();rp=Path(registry_path).resolve();s,sr=_read(sp);r,rr=_read(rp);_unknown(s,set(STYLE_KEYS),"style root")
 for sec,keys in STYLE_KEYS.items():
  if sec not in s:raise VisualizationError(f"Missing style section: {sec}")
  _unknown(s[sec],keys,f"style.{sec}");missing=keys-set(s[sec])
  if missing:raise VisualizationError(f"Missing key(s) in style.{sec}: {', '.join(sorted(missing))}")
 if s["schema"]["version"]!=2:raise VisualizationError("Unsupported style schema version")
 if not isinstance(s["font"]["family"],str) or not s["font"]["family"].strip():raise VisualizationError("font.family must be a nonempty family name")
 for k,v in s["font"].items():
  if k.endswith("_pt"):_positive(v,f"font.{k}")
 if (s["font"]["normal_weight"],s["font"]["panel_letter_weight"])!=("normal","bold"):raise VisualizationError("Font weights must be normal and bold")
 for k,v in s["layout"].items():
  if k!="default_columns":_positive(v,f"layout.{k}")
 if s["layout"]["default_columns"]!=[1,2,2,2,3,3,3]:raise VisualizationError("Invalid default columns")
 a=s["axes"]
 if a["grid"] is not False or a["minor_ticks"] is not False or a["tick_direction"]!="in":raise VisualizationError("Axes require grid/minor false and inward ticks")
 for k in ("major_length_pt","major_width_pt","major_pad_pt","major_target"):_positive(a[k],f"axes.{k}")
 if s["export"]["formats"]!=["png","eps"] or s["export"]["dpi"]!=300 or s["export"]["transparent"] is not False:raise VisualizationError("Export requires opaque PNG300 then EPS")
 d=s['decoration']
 if not isinstance(d['grid'],bool):raise VisualizationError('decoration.grid must be boolean')
 for key,value in d.items():
  if key.endswith('_alpha'):
   if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:raise VisualizationError(f'decoration.{key} must be between 0 and 1')
  elif key.endswith('_pt'):_positive(value,f'decoration.{key}')
  elif key!='grid' and (not isinstance(value,str) or re.fullmatch(r'#[0-9a-fA-F]{6}',value) is None):raise VisualizationError(f'Invalid decoration color: {key}')
 _unknown(s["backend"]["rcparams"],ALLOWED_RCPARAMS,"style.backend.rcparams");_unknown(r,{"schema","figures","semantics"},"registry root")
 if r.get("schema",{}).get("version")!=1 or not isinstance(r.get("figures"),dict) or not isinstance(r.get("semantics"),dict):raise VisualizationError("Invalid registry schema")
 for sid,sem in r["semantics"].items():
  _unknown(sem,SEMANTIC_KEYS,f"semantics.{sid}")
  if set(sem)!=SEMANTIC_KEYS or not all(isinstance(x,str) and x.strip() for x in sem.values()):raise VisualizationError(f"Invalid semantics.{sid}")
 for fid,f in r["figures"].items():
  _unknown(f,FIGURE_KEYS,f"figures.{fid}");req={"status","kind","name","xlabel","ylabel","series","order","scale"}
  if req-set(f):raise VisualizationError(f"Missing required registry keys for {fid}")
  if f["status"] not in {"draft","approved"} or f["kind"] not in {"ecdf","histogram","bootstrap_histogram","distribution_triptych","stacked_bar","dotplot","line","line_histogram","distance_map","radar"} or f["scale"] not in {"linear","log"}:raise VisualizationError(f"Invalid status/kind/scale for {fid}")
  if not all(isinstance(f[k],str) and f[k].strip() for k in ("name","xlabel","ylabel")):raise VisualizationError(f"Invalid labels for {fid}")
  if f["series"]!=f["order"] or not f["series"] or len(set(f["series"]))!=len(f["series"]) or set(f["series"])-set(r["semantics"]):raise VisualizationError(f"Invalid series/order for {fid}")
  map_fields={"colorbar_label","color_scale_group","colormap"}
  if f["kind"]=="distance_map":
   if (not all(isinstance(f.get(key),str) and f[key].strip() for key in map_fields)
       or len(f["series"])!=1 or f["scale"]!="linear" or f["colormap"] not in {"Greys","lilac"}):raise VisualizationError(f"Invalid distance map specification for {fid}")
  elif map_fields&set(f):raise VisualizationError(f"Distance map settings require a distance map for {fid}")
  if "bin_rule" in f and f["bin_rule"]!="pooled_fd_sturges":raise VisualizationError(f"Invalid bin_rule for {fid}")
  if "bins" in f and (isinstance(f["bins"],bool) or not isinstance(f["bins"],int) or f["bins"]<1):raise VisualizationError(f"Invalid bins for {fid}")
  if "xlim" in f and (not isinstance(f["xlim"],list) or len(f["xlim"])!=2 or not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in f["xlim"]) or f["xlim"][0]>=f["xlim"][1]):raise VisualizationError(f"Invalid xlim for {fid}")
  if f["scale"]=="log" and "xlim" in f and f["xlim"][0]<=0:raise VisualizationError(f"Log xlim must be positive for {fid}")
  if f["kind"]=="ecdf":
   if "ylim" not in f or not isinstance(f["ylim"],list) or len(f["ylim"])!=2 or not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in f["ylim"]) or f["ylim"][0]>=f["ylim"][1]:raise VisualizationError(f"ECDF ylim must be two ascending finite values for {fid}")
  elif f["kind"] in {"histogram","bootstrap_histogram"}:
   if not isinstance(f.get("density"),bool):raise VisualizationError(f"Histogram density must be boolean for {fid}")
   y=f.get("ylim")
   if not isinstance(y,list) or len(y) not in {1,2} or not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in y) or (len(y)==2 and y[0]>=y[1]):raise VisualizationError(f"Histogram ylim must be a finite bottom or ascending pair for {fid}")
   if f["kind"]=="histogram" and not ({"edges_start","edges_stop","edges_count"}<=set(f) or f.get("bin_rule")=="pooled_fd_sturges"):raise VisualizationError(f"Histogram requires fixed edges or pooled bin rule for {fid}")
   if f["kind"]=="bootstrap_histogram" and "bins" not in f:raise VisualizationError(f"Bootstrap histogram requires bins for {fid}")
  edgekeys={"edges_start","edges_stop","edges_count"}&set(f)
  if edgekeys and (edgekeys!={"edges_start","edges_stop","edges_count"} or not all(isinstance(f[k],(int,float)) and not isinstance(f[k],bool) and math.isfinite(f[k]) for k in ("edges_start","edges_stop")) or f["edges_stop"]<=f["edges_start"] or isinstance(f["edges_count"],bool) or not isinstance(f["edges_count"],int) or f["edges_count"]<2):raise VisualizationError(f"Invalid edge specification for {fid}")
 for key,value in s["content"].items():
  if not isinstance(value,bool):raise VisualizationError(f"content.{key} must be boolean")
 overrides=copy.deepcopy(style_overrides or {})
 s=resolve_style(s,overrides)
 return Protocol(s,r,sha256(sr).hexdigest(),sha256(rr).hexdigest(),sp,rp,overrides)
def _integrity(p):
 if sha256(p.style_path.read_bytes()).hexdigest()!=p.style_hash or sha256(p.registry_path.read_bytes()).hexdigest()!=p.registry_hash:raise VisualizationError("Protocol files changed; reload")
 if resolve_style(tomllib.loads(p.style_path.read_text(encoding="utf-8")),p.style_overrides)!=p.style or tomllib.loads(p.registry_path.read_text(encoding="utf-8"))!=p.registry:raise VisualizationError("Protocol mappings were mutated; reload")
def require_font(family):
 from matplotlib import font_manager
 if not any(f.name.casefold()==family.casefold() for f in font_manager.fontManager.ttflist):
  raise VisualizationError(f"{family} is not installed; font fallback is prohibited")

def require_arial():
 require_font("Arial")
def apply_style(p):
 import matplotlib as mpl
 s=p.style;f=s["font"];a=s["axes"];c=s["color"];require_font(f["family"])
 rc={"font.family":f["family"],"font.weight":f["normal_weight"],"font.size":f["tick_pt"],"axes.labelsize":f["axis_label_pt"],"axes.titlesize":f["panel_heading_pt"],"axes.labelweight":f["normal_weight"],"axes.titleweight":f["normal_weight"],"xtick.labelsize":f["tick_pt"],"ytick.labelsize":f["tick_pt"],"legend.fontsize":f["legend_pt"],"axes.linewidth":s["line"]["axes_pt"],"lines.linewidth":s["line"]["data_pt"],"lines.markersize":s["marker"]["size_pt"],"lines.markeredgewidth":s["marker"]["edge_pt"],"lines.markerfacecolor":s["marker"]["face"],"axes.edgecolor":c["foreground"],"axes.labelcolor":c["foreground"],"text.color":c["foreground"],"xtick.color":c["foreground"],"ytick.color":c["foreground"],"figure.facecolor":c["background"],"axes.facecolor":c["background"],"axes.grid":a["grid"],"xtick.direction":a["tick_direction"],"ytick.direction":a["tick_direction"],"xtick.top":False,"ytick.right":False,"xtick.minor.visible":False,"ytick.minor.visible":False,"xtick.major.size":a["major_length_pt"],"ytick.major.size":a["major_length_pt"],"xtick.major.width":a["major_width_pt"],"ytick.major.width":a["major_width_pt"],"xtick.major.pad":a["major_pad_pt"],"ytick.major.pad":a["major_pad_pt"],"axes.spines.left":True,"axes.spines.right":True,"axes.spines.top":True,"axes.spines.bottom":True};rc.update(s["backend"]["rcparams"]);mpl.rcParams.update(rc)
def layout(n,p,*,columns=None,legend_rows=0,width_mm=None):
 import matplotlib.pyplot as plt
 from matplotlib.ticker import MaxNLocator
 if not isinstance(n,int) or not 1<=n<=26:raise VisualizationError("Panel count must be 1..26")
 l=p.style["layout"];cols=columns if columns is not None else (l["default_columns"][n-1] if n<=7 else 3)
 if not isinstance(cols,int) or not 1<=cols<=min(3,n):raise VisualizationError("columns must be 1..min(3,n)")
 if width_mm is not None:
  _positive(width_mm,"width_mm");width=float(width_mm)
 else:width=l["single_width_mm"] if cols==1 else l["multi_width_mm"]
 rows=(n+cols-1)//cols;pw=(width-l["left_mm"]-l["right_mm"]-(cols-1)*l["hgap_mm"])/cols
 if pw<=0:raise VisualizationError("width_mm is too small for physical margins")
 ph=pw/l["panel_aspect"];leg=legend_rows*l["legend_row_mm"]+(l["legend_gap_mm"] if legend_rows else 0);height=l["bottom_mm"]+l["top_mm"]+leg+rows*ph+(rows-1)*l["vgap_mm"];fig=plt.figure(figsize=(width/MM_PER_INCH,height/MM_PER_INCH));axes=[];a=p.style["axes"]
 for i in range(n):
  row=i//cols;nr=min(cols,n-row*cols);col=i%cols;x=l["left_mm"]+(cols-nr)*(pw+l["hgap_mm"])/2+col*(pw+l["hgap_mm"]);y=l["bottom_mm"]+(rows-1-row)*(ph+l["vgap_mm"]);ax=fig.add_axes([x/width,y/height,pw/width,ph/height]);axes.append(ax);ax.tick_params(top=False,right=False,bottom=True,left=True,direction="in",length=a["major_length_pt"],width=a["major_width_pt"],pad=a["major_pad_pt"]);ax.minorticks_off();ax.grid(False);ax.xaxis.set_major_locator(MaxNLocator(a["major_target"]));ax.yaxis.set_major_locator(MaxNLocator(a["major_target"]));ax.text(a["panel_label_x_mm"]/pw,1+a["panel_label_y_mm"]/ph,chr(97+i),transform=ax.transAxes,fontsize=p.style["font"]["panel_letter_pt"],fontweight=p.style["font"]["panel_letter_weight"],va="bottom") if p.style["content"]["panel_letters"] else None
 return fig,axes
def finite(values,*,policy="raise"):
 if policy not in {"raise","drop"}:raise VisualizationError("finite_policy must be raise or drop")
 a=np.asarray(values,float);m=np.isfinite(a)
 if not m.all() and policy=="raise":raise VisualizationError("Non-finite values present; select drop explicitly")
 a=a[m]
 if not len(a):raise VisualizationError("No finite observations")
 return a
def ecdf(values,*,finite_policy="raise"):x=np.sort(finite(values,policy=finite_policy),kind="mergesort");return x,np.arange(1,len(x)+1)/len(x)
def pooled_edges(series,*,finite_policy="raise"):
 x=np.concatenate([finite(v,policy=finite_policy) for v in series])
 if x.min()==x.max():return np.array([x[0]-.5,x[0]+.5])
 q=np.percentile(x,[25,75]);iqr=q[1]-q[0];bins=int(np.ceil((x.max()-x.min())/(2*iqr/np.cbrt(len(x))))) if iqr>0 else int(np.ceil(np.log2(len(x)))+1);return np.linspace(x.min(),x.max(),max(1,bins)+1)
def _record(fig,d):fig._phonetics_resolution=d
def plot_ecdf(ax,series,figure,p,*,finite_policy="raise"):
 counts={}
 for sid in figure["order"]:
  x,y=ecdf(series[sid],finite_policy=finite_policy);counts[sid]=len(x);sem=p.registry["semantics"][sid];ax.step(x,y,where="post",label=sem["label"],color=sem["color"],linestyle=sem["linestyle"],marker=None,linewidth=p.style["line"]["data_pt"])
 ax.set(xlabel=figure["xlabel"],ylabel=figure["ylabel"],ylim=tuple(figure["ylim"]),xscale=figure["scale"]);ax.set_xlim(tuple(figure["xlim"])) if "xlim" in figure else None;_record(ax.figure,{"kind":"ecdf","finite_policy":finite_policy,"counts":counts,"limits":{"x":list(ax.get_xlim()),"y":list(ax.get_ylim())}})
def plot_histogram(ax,series,figure,p,*,edges=None,finite_policy="raise"):
 arr=[finite(series[s],policy=finite_policy) for s in figure["order"]];edges=np.linspace(figure["edges_start"],figure["edges_stop"],figure["edges_count"]) if edges is None and "edges_count" in figure else edges;edges=np.histogram_bin_edges(np.concatenate(arr),bins=figure["bins"]) if edges is None and "bins" in figure else (pooled_edges(arr) if edges is None else np.asarray(edges,float));edges=np.asarray(edges,float)
 if len(edges)<2 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges)>0):raise VisualizationError("Histogram edges must be finite and strictly increasing")
 for sid,x in zip(figure["order"],arr):
  sem=p.registry["semantics"][sid];ax.hist(x,bins=edges,density=figure["density"],histtype="step",label=sem["label"],color=sem["color"],linestyle=sem["linestyle"],linewidth=p.style["line"]["data_pt"])
 ax.set(xlabel=figure["xlabel"],ylabel=figure["ylabel"],xscale=figure["scale"]);ax.set_ylim(tuple(figure["ylim"])) if len(figure["ylim"])==2 else ax.set_ylim(bottom=figure["ylim"][0]);ax.set_xlim(tuple(figure["xlim"])) if "xlim" in figure else None;_record(ax.figure,{"kind":figure["kind"],"histogram_edges":edges.tolist(),"finite_policy":finite_policy,"counts":{s:len(x) for s,x in zip(figure["order"],arr)},"limits":{"x":list(ax.get_xlim()),"y":list(ax.get_ylim())}});return edges
def shared_legend(fig,axes,p,*,rows=1):
 h,l=axes[0].get_legend_handles_labels();c=p.style["legend"];return fig.legend(h,l,loc=c["location"],ncol=min(c["max_per_row"],max(1,int(np.ceil(len(l)/rows)))),frameon=False,handlelength=c["handle_length_em"],columnspacing=c["column_spacing_em"])
def export_figure(fig,output_dir,stem,figure_id,p,*,scientific_provenance,overwrite=None):
 _integrity(p);apply_content(fig,p);spec=p.figure(figure_id)
 if spec["status"]!="approved":raise VisualizationError(f"Figure {figure_id!r} is draft; approval required")
 if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*",stem) or stem in {".",".."}:raise VisualizationError("Unsafe export stem")
 prov=dict(scientific_provenance)
 if not re.fullmatch(r"[0-9a-fA-F]{64}",str(prov.get("source_digest",""))):raise VisualizationError("source_digest must be SHA-256 hex")
 require_font(p.style["font"]["family"]);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
 if not out.is_dir():raise VisualizationError("Export target is not a directory")
 paths=[out/f"{stem}.{x}" for x in p.style["export"]["formats"]];mp=out/f"{stem}.metadata.json";allow=p.style["export"]["overwrite"] if overwrite is None else overwrite
 if not allow and any(x.exists() for x in paths+[mp]):raise FileExistsError("Refusing to overwrite export or metadata")
 apply_decoration(fig,p)
 from matplotlib.colors import to_rgba_array
 for a in fig.findobj():
  if hasattr(a,"get_visible") and not a.get_visible():continue
  alpha=a.get_alpha() if hasattr(a,"get_alpha") else None
  if alpha is not None and 0<alpha<1:raise VisualizationError("EPS forbids partial transparency")
  for getter in ("get_color","get_markerfacecolor","get_markeredgecolor","get_facecolor","get_edgecolor"):
   if not hasattr(a,getter):continue
   try: rgba=to_rgba_array(getattr(a,getter)())
   except (TypeError,ValueError):continue
   if rgba.size and np.any((rgba[:,3]>0)&(rgba[:,3]<1)):raise VisualizationError("EPS forbids RGBA partial transparency")
 fig.canvas.draw();renderer=fig.canvas.get_renderer();box=fig.get_window_extent(renderer)
 from matplotlib.legend import Legend
 from matplotlib.text import Text
 ticks=set();tick_labels=set()
 for ax in fig.axes:
  for axis in (ax.xaxis,ax.yaxis):
   tick_labels.update(axis.get_ticklabels())
   lo,hi=sorted(axis.get_view_interval());tol=max(1,abs(hi-lo))*1e-12
   for tick in axis._update_ticks():
    loc=tick.get_loc()
    if math.isfinite(loc) and lo-tol<=loc<=hi+tol:
     ticks.update(x for x in (tick.label1,tick.label2) if x.get_visible())
 for a in fig.findobj(lambda x:isinstance(x,(Text,Legend))):
  if a in tick_labels and a not in ticks:continue
  if not a.get_visible():continue
  b=a.get_window_extent(renderer)
  if b.width and b.height and (b.x0<box.x0-1 or b.y0<box.y0-1 or b.x1>box.x1+1 or b.y1>box.y1+1):raise VisualizationError(f"Visible text or legend is clipped: {a.get_text() if isinstance(a, Text) else type(a).__name__!r}; bounds={b.bounds}; canvas={box.bounds}")
 meta={"schema_version":1,"config_schema_version":p.style["schema"]["version"],"figure_id":figure_id,"style_hash":p.style_hash,"registry_hash":p.registry_hash,"resolved_style":p.style,"style_overrides":p.style_overrides,"resolved_style_hash":sha256(json.dumps(p.style,sort_keys=True).encode()).hexdigest(),"resolved_figure":spec,"resolved_data":getattr(fig,"_phonetics_resolution",{}),"scientific_provenance":prov};temps=[]
 try:
  for dest in paths:
   t=dest.with_name(dest.stem+".tmp"+dest.suffix);temps.append(t)
   import matplotlib as mpl
   with mpl.rc_context({"savefig.bbox":None,"savefig.pad_inches":0,"savefig.dpi":p.style["export"]["dpi"],"savefig.facecolor":p.style["color"]["background"],"savefig.transparent":False}):fig.savefig(t,format=dest.suffix[1:],dpi=p.style["export"]["dpi"],bbox_inches=None,pad_inches=0,transparent=False,facecolor=p.style["color"]["background"],metadata={"Creator":"phonetics.visualization"})
  mt=mp.with_name(mp.stem+".tmp"+mp.suffix);temps.append(mt);mt.write_text(json.dumps(meta,indent=2,sort_keys=True))
  for t,d in zip(temps,paths+[mp]):os.replace(t,d)
 finally:
  for t in temps:
   if t.exists():t.unlink()
 return paths
def create_snapshot(destination,p):
 _integrity(p);d=Path(destination)
 if d.exists():raise FileExistsError("Snapshot destination must be new")
 d.mkdir(parents=True);srcs={"__init__.py":ROOT/"__init__.py","core.py":ROOT/"core.py","README.md":ROOT/"README.md","style.toml":p.style_path,"registry.toml":p.registry_path};hashes={}
 for n,src in srcs.items():shutil.copy2(src,d/n);hashes[n]=sha256((d/n).read_bytes()).hexdigest()
 (d/"snapshot.json").write_text(json.dumps({"schema_version":1,"files":hashes,"style_hash":p.style_hash,"registry_hash":p.registry_hash,"style_overrides":p.style_overrides},indent=2,sort_keys=True));return d
def verify_snapshot(destination):
 d=Path(destination);m=json.loads((d/"snapshot.json").read_text());expected={"__init__.py","core.py","README.md","style.toml","registry.toml"}
 if m.get("schema_version")!=1 or set(m.get("files",{}))!=expected or {x.name for x in d.iterdir()}!=expected|{"snapshot.json"}:raise VisualizationError("Invalid snapshot manifest or file set")
 for n,w in m["files"].items():
  if sha256((d/n).read_bytes()).hexdigest()!=w:raise VisualizationError(f"Snapshot hash mismatch: {n}")
 if m["files"]["style.toml"]!=m.get("style_hash") or m["files"]["registry.toml"]!=m.get("registry_hash"):raise VisualizationError("Snapshot config hashes do not match payload")

# CamGeneratorFusion_v7_1.py
# Fusion 360 Script (not an Add-In)
# v7_1 changes:
#   - Sketch mode now supports BOTH Fit-Point (Fitted) and Control-Point splines.
#   - Uses spline.geometry.evaluator (NurbsCurve3D) to sample, fixing 'no evaluator' error.
#   - Keeps all v7 features: preview, analysis, smoothing, hub/key/screw, CSV/DRDF, unit handling.
#
import adsk.core, adsk.fusion, traceback, math, csv

# ------------------ Helpers ------------------
def mm2cm(x_mm: float) -> float: return float(x_mm) * 0.1
def cm2mm(x_cm: float) -> float: return float(x_cm) * 10.0

def linspace(a, b, n):
    if n <= 1: return [a]
    step = (b - a) / float(n - 1)
    return [a + i * step for i in range(n)]

def interp_xy(xs, ys, xq):
    if not xs or not ys or len(xs) != len(ys):
        raise ValueError('Interpolation arrays invalid.')
    pairs = sorted(zip(xs, ys), key=lambda p: p[0])
    xs = [p[0] for p in pairs]; ys = [p[1] for p in pairs]
    x_min, x_max = xs[0], xs[-1]
    rng = x_max - x_min
    if rng <= 0: raise ValueError('Theta domain degenerate.')
    x = xq
    while x < x_min: x += rng
    while x > x_max: x -= rng
    for i in range(len(xs)-1):
        if xs[i] <= x <= xs[i+1]:
            dx = xs[i+1] - xs[i]
            t = 0 if dx == 0 else (x - xs[i]) / dx
            return ys[i] + t * (ys[i+1] - ys[i])
    return ys[-1]

def cycloidal_profile(theta_deg, rise_deg, rise_mm):
    s = theta_deg / max(1e-9, rise_deg)
    return rise_mm * (s - (1/(2*math.pi)) * math.sin(2*math.pi*s))

def poly345_profile(theta_deg, rise_deg, rise_mm):
    s = theta_deg / max(1e-9, rise_deg)
    return rise_mm * (10*s**3 - 15*s**4 + 6*s**5)

def load_csv(path):
    thetas, disps = [], []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2: continue
            try:
                th = float(row[0]); dy = float(row[1])
            except: continue
            thetas.append(th); disps.append(dy)
    if not thetas: raise RuntimeError('CSV에 유효한 데이터가 없습니다.')
    pairs = sorted(zip(thetas, disps), key=lambda p: p[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]

def _first_spline_geometry(sketch: adsk.fusion.Sketch):
    # Try Fit-Point (Fitted) splines first
    try:
        fps = sketch.sketchCurves.sketchFittedSplines
        if fps and fps.count > 0:
            for i in range(fps.count):
                sp = fps.item(i)
                try:
                    geom = sp.geometry  # NurbsCurve3D
                    if geom and hasattr(geom, 'evaluator'):
                        return geom
                except: pass
    except: pass
    # Then Control-Point splines
    try:
        cps = sketch.sketchCurves.sketchControlPointSplines
        if cps and cps.count > 0:
            for i in range(cps.count):
                sp = cps.item(i)
                try:
                    geom = sp.geometry  # NurbsCurve3D
                    if geom and hasattr(geom, 'evaluator'):
                        return geom
                except: pass
    except: pass
    return None

def sample_sketch_waveform(sketch: adsk.fusion.Sketch):
    # Use Nurbs geometry evaluator for robust sampling
    geom = _first_spline_geometry(sketch)
    if not geom:
        raise RuntimeError('스케치에서 스플라인(피트포인트/컨트롤포인트)을 찾지 못했거나 geometry를 읽을 수 없습니다.')
    eval3d = geom.evaluator
    ok, pmin, pmax = eval3d.getParameterExtents()
    if not ok:
        raise RuntimeError('스플라인 파라미터 범위를 가져오지 못했습니다.')
    num = 720
    ps = linspace(pmin, pmax, num)
    xs, ys = [], []
    for p in ps:
        ok, pt = eval3d.getPointAtParameter(p)
        if ok and pt:
            xs.append(pt.x)        # degrees as-is
            ys.append(cm2mm(pt.y)) # cm -> mm
    if not xs: raise RuntimeError('스케치에서 샘플링된 점이 없습니다.')
    pairs = sorted(zip(xs, ys), key=lambda t: t[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]

# Smoothing
def moving_average(values, win):
    if win <= 1: return values[:]
    half = win // 2
    out = []
    for i in range(len(values)):
        s = 0.0; c = 0
        for j in range(i-half, i+half+1):
            if 0 <= j < len(values):
                s += values[j]; c += 1
        out.append(s / max(1, c))
    return out

def chaikin_once(points):
    n = len(points)
    if n < 3: return points[:]
    out = [points[0]]
    for i in range(n-1):
        q = 0.75*points[i] + 0.25*points[i+1]
        r = 0.25*points[i] + 0.75*points[i+1]
        out.extend([q, r])
    out.append(points[-1])
    return out

def chaikin_iter(values, iters):
    pts = values[:]
    for _ in range(max(0, iters)):
        pts = chaikin_once(pts)
    if len(pts) == len(values): return pts
    res = []
    for k in range(len(values)):
        t = k*(len(pts)-1)/max(1, (len(values)-1))
        i = int(math.floor(t)); u = t - i
        if i >= len(pts)-1: res.append(pts[-1])
        else: res.append((1-u)*pts[i] + u*pts[i+1])
    return res

# Geometry
def build_pitch_points(Rb_mm, thetas, disps_mm):
    pts = []
    Rb_cm = mm2cm(Rb_mm)
    for th, dy in zip(thetas, disps_mm):
        r_cm = Rb_cm + mm2cm(dy)
        ang  = math.radians(th)
        x = r_cm * math.cos(ang)
        y = r_cm * math.sin(ang)
        pts.append(adsk.core.Point3D.create(x, y, 0))
    return pts

def curvature_radius(points):
    radii = []
    for i in range(1, len(points)-1):
        p0 = points[i-1]; p1 = points[i]; p2 = points[i+1]
        x1, y1 = p0.x, p0.y; x2, y2 = p1.x, p1.y; x3, y3 = p2.x, p2.y
        a = math.hypot(x2-x1, y2-y1); b = math.hypot(x3-x2, y3-y2); c = math.hypot(x3-x1, y3-y1)
        s = max(1e-12, (a+b+c)/2.0)
        area = max(1e-12, math.sqrt(max(0.0, s*(s-a)*(s-b)*(s-c))))
        R = (a*b*c)/(4.0*area)
        radii.append(R)  # cm
    return radii

def pressure_angles(points):
    alphas_deg = []
    n = len(points)
    for i in range(n):
        i0 = max(0, i-1); i1 = min(n-1, i+1)
        p0 = points[i0]; p1 = points[i]; p2 = points[i1]
        tx = p2.x - p0.x; ty = p2.y - p0.y
        norm = math.hypot(tx, ty)
        if norm < 1e-9: alphas_deg.append(0.0); continue
        tx /= norm; ty /= norm
        nx, ny =  ty, -tx
        theta = math.atan2(p1.y, p1.x)
        urx, ury = math.cos(theta), math.sin(theta)
        dot = max(-1.0, min(1.0, nx*urx + ny*ury))
        ang = math.degrees(math.acos(abs(dot)))
        alphas_deg.append(ang)
    return alphas_deg

# ------------------ Build helpers ------------------
def make_sketch_from_points(root, name, points):
    sk = root.sketches.add(root.xYConstructionPlane)
    sk.name = name
    oc = adsk.core.ObjectCollection.create()
    for p in points: oc.add(p)
    spline = sk.sketchCurves.sketchFittedSplines.add(oc)
    spline.isClosed = True
    return sk, spline

def offset_profile_from_spline(root, spline, inward_mm):
    sk = root.sketches.add(root.xYConstructionPlane)
    sk.name = 'Cam_Profile'
    proj_ent = sk.project(spline)
    col = adsk.core.ObjectCollection.create()
    if isinstance(proj_ent, adsk.core.ObjectCollection):
        for e in proj_ent: col.add(e)
    else:
        col.add(proj_ent)
    ptInside = adsk.core.Point3D.create(mm2cm(1.0), 0, 0)
    sk.offset(col, ptInside, -mm2cm(inward_mm))
    return sk

def extrude_profile_to_body(root, profile_sketch, thick_mm, body_name='CamBody'):
    prof = None; maxA = -1.0
    for pr in profile_sketch.profiles:
        try: area = pr.areaProperties(adsk.fusion.CalculationAccuracy.MediumCalculationAccuracy).area
        except: area = 0.0
        if area > maxA: maxA = area; prof = pr
    if not prof: return None
    extrudes = root.features.extrudeFeatures
    dist = adsk.core.ValueInput.createByString(f'{thick_mm} mm')
    ext = extrudes.addSimple(prof, dist, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    ext.name = body_name
    return ext

def add_bore_and_features(root, body: adsk.fusion.ExtrudeFeature, bore_mm, hubOD_mm, hubExtra_mm,
                          key_enable, key_width_mm, key_depth_mm,
                          screw_enable, screw_d_mm, screw_radius_mm, screw_angle_deg):
    if not body: return
    # Bore
    try:
        sk = root.sketches.add(root.xYConstructionPlane); sk.name = 'Cam_Bore'
        sk.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0,0,0), mm2cm(bore_mm*0.5))
        prof = sk.profiles.item(0)
        root.features.extrudeFeatures.addSimple(
            prof, adsk.core.ValueInput.createByString('100 mm'),
            adsk.fusion.FeatureOperations.CutFeatureOperation).name = 'Bore'
    except: pass
    # Hub boss
    try:
        if hubExtra_mm > 0 and hubOD_mm > 0:
            skH = root.sketches.add(root.xYConstructionPlane); skH.name = 'Cam_Hub'
            skH.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(0,0,0), mm2cm(hubOD_mm*0.5))
            profH = skH.profiles.item(0)
            root.features.extrudeFeatures.addSimple(
                profH, adsk.core.ValueInput.createByString(f'{hubExtra_mm} mm'),
                adsk.fusion.FeatureOperations.JoinFeatureOperation).name = 'HubBoss'
    except: pass
    # Keyway
    try:
        if key_enable and key_width_mm > 0 and key_depth_mm > 0:
            skK = root.sketches.add(root.xYConstructionPlane); skK.name = 'Cam_Keyway'
            w = mm2cm(key_width_mm); d = mm2cm(key_depth_mm)
            rect = skK.sketchCurves.sketchLines.addCenterPointRectangle(
                adsk.core.Point3D.create(0, mm2cm(bore_mm*0.5) + d/2, 0),
                adsk.core.Point3D.create(w/2, mm2cm(bore_mm*0.5) + d, 0))
            profK = skK.profiles.item(0)
            root.features.extrudeFeatures.addSimple(
                profK, adsk.core.ValueInput.createByString('100 mm'),
                adsk.fusion.FeatureOperations.CutFeatureOperation).name = 'Keyway'
    except: pass
    # Set screw
    try:
        if screw_enable and screw_d_mm > 0 and screw_radius_mm > 0:
            ang = math.radians(screw_angle_deg)
            x = mm2cm(screw_radius_mm) * math.cos(ang); y = mm2cm(screw_radius_mm) * math.sin(ang)
            skS = root.sketches.add(root.xYConstructionPlane); skS.name = 'Cam_SetScrew'
            skS.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(x,y,0), mm2cm(screw_d_mm*0.5))
            profS = skS.profiles.item(0)
            root.features.extrudeFeatures.addSimple(
                profS, adsk.core.ValueInput.createByString('100 mm'),
                adsk.fusion.FeatureOperations.CutFeatureOperation).name = 'SetScrew'
    except: pass

# Analysis
def curvature_radius(points):
    radii = []
    for i in range(1, len(points)-1):
        p0 = points[i-1]; p1 = points[i]; p2 = points[i+1]
        x1, y1 = p0.x, p0.y; x2, y2 = p1.x, p1.y; x3, y3 = p2.x, p2.y
        a = math.hypot(x2-x1, y2-y1); b = math.hypot(x3-x2, y3-y2); c = math.hypot(x3-x1, y3-y1)
        s = max(1e-12, (a+b+c)/2.0)
        area = max(1e-12, math.sqrt(max(0.0, s*(s-a)*(s-b)*(s-c))))
        R = (a*b*c)/(4.0*area)
        radii.append(R)  # cm
    return radii

def pressure_angles(points):
    alphas_deg = []
    n = len(points)
    for i in range(n):
        i0 = max(0, i-1); i1 = min(n-1, i+1)
        p0 = points[i0]; p1 = points[i]; p2 = points[i1]
        tx = p2.x - p0.x; ty = p2.y - p0.y
        norm = math.hypot(tx, ty)
        if norm < 1e-9: alphas_deg.append(0.0); continue
        tx /= norm; ty /= norm
        nx, ny =  ty, -tx
        theta = math.atan2(p1.y, p1.x)
        urx, ury = math.cos(theta), math.sin(theta)
        dot = max(-1.0, min(1.0, nx*urx + ny*ury))
        ang = math.degrees(math.acos(abs(dot)))
        alphas_deg.append(ang)
    return alphas_deg

def analyze_and_warn(ui, Rb_mm, thetas, disps_mm, roller_mm, max_press_ok_deg):
    pts = build_pitch_points(Rb_mm, thetas, disps_mm)
    alphas = pressure_angles(pts); max_alpha = max([abs(a) for a in alphas]) if alphas else 0.0
    radii_cm = curvature_radius(pts); min_r_cm = min(radii_cm) if radii_cm else 1e9
    min_r_mm = cm2mm(min_r_cm); undercut = (min_r_mm < roller_mm)
    msgs = []
    msgs.append(f'Max pressure angle ≈ {max_alpha:.1f}° (limit {max_press_ok_deg}°)')
    msgs.append(f'Min curvature radius ≈ {min_r_mm:.2f} mm vs roller {roller_mm:.2f} mm -> ' + ('UNDERCUT RISK' if undercut else 'OK'))
    if max_alpha > max_press_ok_deg:
        msgs.append('⚠️ Pressure angle exceeds limit. Consider: increase Rb, smooth waveform, reduce rise slope, or use larger roller.')
    if undercut:
        msgs.append('⚠️ Undercut risk (ρ_min < Rr). Consider: increase Rb, smoothing, or reduce roller radius offset.')
    ui.messageBox('\n'.join(msgs), 'Cam Analysis')
    return max_alpha, min_r_mm, undercut

# ------------------ UI / Command ------------------
_handlers = []

class CommandCreatedHandler(adsk.core.CommandCreatedEventHandler):
    def __init__(self): super().__init__()
    def notify(self, args):
        try:
            cmd = adsk.core.Command.cast(args.command); inputs = cmd.commandInputs
            grpMode = inputs.addGroupCommandInput('grpMode', 'Input Mode')
            modeInputs = grpMode.children
            rb = modeInputs.addRadioButtonGroupCommandInput('mode', 'Mode')
            rb.listItems.add('CSV (theta_deg, disp_mm)', True)
            rb.listItems.add('Sketch "Waveform"', False)
            rb.listItems.add('Built-in DRDF', False)

            grpCSV = inputs.addGroupCommandInput('grpCSV', 'CSV Options')
            csvInputs = grpCSV.children
            pathStr = csvInputs.addStringValueInput('csvPath', 'CSV File', '')
            btnCSV  = csvInputs.addBoolValueInput('browseCSV', 'Browse…', False, '', True)

            grpSK = inputs.addGroupCommandInput('grpSK', 'Sketch Options')
            skInputs = grpSK.children
            ddSketch = skInputs.addDropDownCommandInput('sketchPick', 'Sketch', adsk.core.DropDownStyles.TextListDropDownStyle)
            app = adsk.core.Application.get(); design = adsk.fusion.Design.cast(app.activeProduct); root = design.rootComponent if design else None
            if root:
                anyWave = False
                for sk in root.sketches:
                    isWave = (sk.name.lower() == 'waveform'); ddSketch.listItems.add(sk.name, isWave, ''); anyWave = anyWave or isWave
                if not anyWave and ddSketch.listItems.count>0:
                    ddSketch.listItems.item(0).isSelected = True
            if ddSketch.listItems.count == 0: ddSketch.listItems.add('(no sketches)', True, '')

            grpDRDF = inputs.addGroupCommandInput('grpDRDF', 'Built-in DRDF')
            drdfInputs = grpDRDF.children
            ddLaw = drdfInputs.addDropDownCommandInput('motionLaw', 'Motion Law', adsk.core.DropDownStyles.TextListDropDownStyle)
            ddLaw.listItems.add('Cycloidal', True, ''); ddLaw.listItems.add('3-4-5 Polynomial', False, '')
            d1 = drdfInputs.addIntegerSpinnerCommandInput('dwell1', 'Dwell 1 (deg)', 0, 360, 1, 60)
            riseDeg = drdfInputs.addIntegerSpinnerCommandInput('riseDeg', 'Rise (deg)', 0, 360, 1, 120)
            d2 = drdfInputs.addIntegerSpinnerCommandInput('dwell2', 'Dwell 2 (deg)', 0, 360, 1, 60)
            fallDeg = drdfInputs.addIntegerSpinnerCommandInput('fallDeg', 'Fall (deg)', 0, 360, 1, 120)
            riseAmt = drdfInputs.addValueInput('riseAmt', 'Rise Amount', 'mm', adsk.core.ValueInput.createByString('10 mm'))

            grpParam = inputs.addGroupCommandInput('grpParam', 'Cam Parameters')
            pInputs = grpParam.children
            Rb = pInputs.addValueInput('Rb', 'Base Radius Rb', 'mm', adsk.core.ValueInput.createByString('30 mm'))
            Rr = pInputs.addValueInput('Rr', 'Roller Radius Rr', 'mm', adsk.core.ValueInput.createByString('5 mm'))
            thick = pInputs.addValueInput('thick', 'Cam Thickness', 'mm', adsk.core.ValueInput.createByString('8 mm'))
            res = pInputs.addValueInput('resDeg', 'Angular Resolution', 'deg', adsk.core.ValueInput.createByString('1 deg'))
            maxPA = pInputs.addValueInput('maxPA', 'Max Pressure Angle', 'deg', adsk.core.ValueInput.createByString('30 deg'))
            baseBias = pInputs.addValueInput('baseBias', 'Base Radius Bias (undercut relief)', 'mm', adsk.core.ValueInput.createByString('0 mm'))

            grpSmooth = inputs.addGroupCommandInput('grpSmooth', 'Smoothing')
            sInputs = grpSmooth.children
            win = sInputs.addIntegerSpinnerCommandInput('maWin', 'Moving Avg Window', 1, 51, 1, 1)
            chai = sInputs.addIntegerSpinnerCommandInput('chaikin', 'Chaikin Iterations', 0, 5, 1, 0)

            grpPrev = inputs.addGroupCommandInput('grpPrev', 'Preview')
            prevInputs = grpPrev.children
            showPitch = prevInputs.addBoolValueInput('showPitch', 'Show Pitch Sketch', True, '', True)
            showProfile = prevInputs.addBoolValueInput('showProfile', 'Show Profile Sketch', True, '', True)

            grpShaft = inputs.addGroupCommandInput('grpShaft', 'Shaft / Hub Features')
            shInputs = grpShaft.children
            bore = shInputs.addValueInput('bore', 'Bore Diameter', 'mm', adsk.core.ValueInput.createByString('6 mm'))
            hubOD = shInputs.addValueInput('hubOD', 'Hub Outer Diameter', 'mm', adsk.core.ValueInput.createByString('30 mm'))
            hubExtra = shInputs.addValueInput('hubExtra', 'Hub Extra Thickness (+Z)', 'mm', adsk.core.ValueInput.createByString('0 mm'))
            keyEnable = shInputs.addBoolValueInput('keyEnable', 'Add Keyway', True, '', False)
            keyW = shInputs.addValueInput('keyW', 'Key Width', 'mm', adsk.core.ValueInput.createByString('2 mm'))
            keyD = shInputs.addValueInput('keyD', 'Key Depth', 'mm', adsk.core.ValueInput.createByString('1 mm'))
            screwEnable = shInputs.addBoolValueInput('screwEnable', 'Add Set Screw Hole', True, '', False)
            screwD = shInputs.addValueInput('screwD', 'Screw Diameter', 'mm', adsk.core.ValueInput.createByString('3 mm'))
            screwR = shInputs.addValueInput('screwR', 'Screw Radius (from center)', 'mm', adsk.core.ValueInput.createByString('10 mm'))
            screwAng = shInputs.addValueInput('screwAng', 'Screw Angle (deg)', 'deg', adsk.core.ValueInput.createByString('0 deg'))

            grpCSV.isVisible = True; grpSK.isVisible = False; grpDRDF.isVisible = False

            onExec = ExecuteHandler(); cmd.execute.add(onExec); _handlers.append(onExec)
            onInput = InputChangedHandler(); cmd.inputChanged.add(onInput); _handlers.append(onInput)
            onValidate = ValidateInputsHandler(); cmd.validateInputs.add(onValidate); _handlers.append(onValidate)

        except:
            app = adsk.core.Application.get(); ui = app.userInterface
            ui.messageBox('CommandCreated failed:\n{}'.format(traceback.format_exc()))

class InputChangedHandler(adsk.core.InputChangedEventHandler):
    def __init__(self): super().__init__()
    def notify(self, args):
        try:
            cmd = adsk.core.Command.cast(args.firingEvent.sender); inputs = cmd.commandInputs
            mode = adsk.core.RadioButtonGroupCommandInput.cast(inputs.itemById('mode'))
            grpCSV = inputs.itemById('grpCSV'); grpSK = inputs.itemById('grpSK'); grpDRDF = inputs.itemById('grpDRDF')
            if isinstance(args.input, adsk.core.RadioButtonGroupCommandInput) and args.input.id == 'mode':
                idx = mode.selectedItem.index; grpCSV.isVisible = (idx == 0); grpSK.isVisible = (idx == 1); grpDRDF.isVisible = (idx == 2)
            if args.input and args.input.id == 'browseCSV':
                app = adsk.core.Application.get(); ui = app.userInterface
                fd = ui.createFileDialog(); fd.isMultiSelectEnabled = False; fd.title = 'Select CSV file'; fd.filter = 'CSV files (*.csv)'
                if fd.showOpen() == adsk.core.DialogResults.DialogOK:
                    inputs.itemById('csvPath').value = fd.filename
        except:
            app = adsk.core.Application.get(); ui = app.userInterface
            ui.messageBox('InputChanged failed:\n{}'.format(traceback.format_exc()))

class ValidateInputsHandler(adsk.core.ValidateInputsEventHandler):
    def __init__(self): super().__init__()
    def notify(self, args):
        try:
            cmd = adsk.core.Command.cast(args.firingEvent.sender); inputs = cmd.commandInputs
            mode = adsk.core.RadioButtonGroupCommandInput.cast(inputs.itemById('mode')).selectedItem.index
            ok = True
            if mode == 0:
                path = inputs.itemById('csvPath').value.strip(); ok = path.lower().endswith('.csv')
            elif mode == 1:
                dd = adsk.core.DropDownCommandInput.cast(inputs.itemById('sketchPick'))
                ok = (dd.listItems.count > 0 and dd.selectedItem is not None)
            else:
                d1 = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('dwell1')).value
                rdeg = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('riseDeg')).value
                d2 = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('dwell2')).value
                fdeg = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('fallDeg')).value
                ok = (d1 + rdeg + d2 + fdeg == 360)
            args.areInputsValid = ok
        except:
            app = adsk.core.Application.get(); ui = app.userInterface
            ui.messageBox('ValidateInputs failed:\n{}'.format(traceback.format_exc()))

class ExecuteHandler(adsk.core.CommandEventHandler):
    def __init__(self): super().__init__()
    def notify(self, args):
        app = adsk.core.Application.get(); ui = app.userInterface
        try:
            design = adsk.fusion.Design.cast(app.activeProduct); root = design.rootComponent
            inputs = adsk.core.Command.cast(args.firingEvent.sender).commandInputs
            modeIdx = adsk.core.RadioButtonGroupCommandInput.cast(inputs.itemById('mode')).selectedItem.index
            Rb_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('Rb')).value)
            Rr_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('Rr')).value)
            thick_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('thick')).value)
            res_deg = math.degrees(adsk.core.ValueCommandInput.cast(inputs.itemById('resDeg')).value)
            maxPA_deg = math.degrees(adsk.core.ValueCommandInput.cast(inputs.itemById('maxPA')).value)
            baseBias_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('baseBias')).value)
            maWin = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('maWin')).value
            chaIt = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('chaikin')).value
            prevPitch = adsk.core.BoolValueCommandInput.cast(inputs.itemById('showPitch')).value
            prevProfile = adsk.core.BoolValueCommandInput.cast(inputs.itemById('showProfile')).value
            bore_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('bore')).value)
            hubOD_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('hubOD')).value)
            hubExtra_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('hubExtra')).value)
            key_enable = adsk.core.BoolValueCommandInput.cast(inputs.itemById('keyEnable')).value
            keyW_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('keyW')).value)
            keyD_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('keyD')).value)
            screw_enable = adsk.core.BoolValueCommandInput.cast(inputs.itemById('screwEnable')).value
            screwD_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('screwD')).value)
            screwR_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('screwR')).value)
            screwAng_deg = math.degrees(adsk.core.ValueCommandInput.cast(inputs.itemById('screwAng')).value)

            if modeIdx == 0:
                path = inputs.itemById('csvPath').value.strip(); thetas, disps = load_csv(path); source = f'CSV:{path}'
            elif modeIdx == 1:
                dd = adsk.core.DropDownCommandInput.cast(inputs.itemById('sketchPick'))
                pick = dd.selectedItem.name if dd.selectedItem else dd.listItems.item(0).name
                target = None
                for sk in root.sketches:
                    if sk.name == pick: target = sk; break
                if not target: raise RuntimeError('선택한 스케치를 찾을 수 없습니다.')
                thetas, disps = sample_sketch_waveform(target); source = f'Sketch:{pick}'
            else:
                law = adsk.core.DropDownCommandInput.cast(inputs.itemById('motionLaw')).selectedItem.name
                d1 = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('dwell1')).value
                rdeg = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('riseDeg')).value
                d2 = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('dwell2')).value
                fdeg = adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('fallDeg')).value
                riseAmt_mm = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('riseAmt')).value)
                if d1 + rdeg + d2 + fdeg != 360: raise RuntimeError('DRDF 합은 360°이어야 합니다.')
                thetas = []; disps = []; y = 0.0
                for th in range(int(d1)): thetas.append(float(th)); disps.append(y)
                for k in range(int(rdeg)):
                    y = cycloidal_profile(k, rdeg, riseAmt_mm) if law.startswith('Cycloidal') else poly345_profile(k, rdeg, riseAmt_mm)
                    thetas.append(d1 + k); disps.append(y)
                y_top = riseAmt_mm
                for k in range(int(d2)): thetas.append(d1 + rdeg + k); disps.append(y_top)
                for k in range(int(fdeg)):
                    y = y_top - (cycloidal_profile(k, fdeg, riseAmt_mm) if law.startswith('Cycloidal') else poly345_profile(k, fdeg, riseAmt_mm))
                    thetas.append(d1 + rdeg + d2 + k); disps.append(y)
                thetas.append(360.0); disps.append(0.0); source = f'BuiltIn:{law}'

            xs = thetas[:]; ys = disps[:]
            pairs = sorted(zip(xs, ys), key=lambda p:p[0])
            xs = [p[0] for p in pairs]; ys = [p[1] for p in pairs]
            if xs[0] > 0.0: xs.insert(0,0.0); ys.insert(0, ys[0])
            if xs[-1] < 360.0: xs.append(360.0); ys.append(ys[0])
            thetasU = []; dispsU = []; t = 0.0; step = max(0.1, res_deg)
            while t <= 360.0001: thetasU.append(t); dispsU.append(interp_xy(xs, ys, t)); t += step

            if adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('maWin')).value > 1:
                dispsU = moving_average(dispsU, adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('maWin')).value)
            if adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('chaikin')).value > 0:
                dispsU = chaikin_iter(dispsU, adsk.core.IntegerSpinnerCommandInput.cast(inputs.itemById('chaikin')).value)

            if abs(cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('baseBias')).value)) > 1e-9:
                bias = cm2mm(adsk.core.ValueCommandInput.cast(inputs.itemById('baseBias')).value)
                dispsU = [d + bias for d in dispsU]

            pts = build_pitch_points(Rb_mm, thetasU, dispsU)

            spPitch = None
            if adsk.core.BoolValueCommandInput.cast(inputs.itemById('showPitch')).value:
                skP, sp = make_sketch_from_points(root, 'Preview_Pitch', pts); spPitch = sp
            if adsk.core.BoolValueCommandInput.cast(inputs.itemById('showProfile')).value:
                if spPitch is None:
                    skTemp, spTemp = make_sketch_from_points(root, 'Preview_Pitch', pts); spPitch = spTemp
                profSketch = offset_profile_from_spline(root, spPitch, Rr_mm); profSketch.name = 'Preview_Profile'

            maxAlpha, minR_mm, undercut = analyze_and_warn(ui, Rb_mm, thetasU, dispsU, Rr_mm, maxPA_deg)

            skRealPitch, spReal = make_sketch_from_points(root, 'Cam_Pitch', pts)
            camProfileSketch = offset_profile_from_spline(root, spReal, Rr_mm); camProfileSketch.name = 'Cam_Profile'
            camBody = extrude_profile_to_body(root, camProfileSketch, thick_mm, 'CamBody')

            add_bore_and_features(root, camBody, bore_mm, hubOD_mm, hubExtra_mm,
                                  key_enable, keyW_mm, keyD_mm,
                                  screw_enable, screwD_mm, screwR_mm, screwAng_deg)

            ui.messageBox('Cam 생성 완료.\nSource: {}\nMax pressure angle: {:.1f}°  |  Min curvature radius: {:.2f} mm'.format(source, maxAlpha, minR_mm))

        except Exception as e:
            ui.messageBox('Execute failed:\n{}\n\nTrace:\n{}'.format(e, traceback.format_exc()))

def run(context):
    app = adsk.core.Application.get(); ui = app.userInterface
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox('Design 작업공간에서 실행하세요.'); return
        cmdDef = ui.commandDefinitions.itemById('CamGeneratorV7_1')
        if cmdDef: cmdDef.deleteMe()
        cmdDef = ui.commandDefinitions.addButtonDefinition('CamGeneratorV7_1', 'Cam Generator (v7.1)', 'Generate cam with sketch support for Fitted/Control splines')
        onCreate = CommandCreatedHandler(); cmdDef.commandCreated.add(onCreate); _handlers.append(onCreate)
        cmdDef.execute(); adsk.autoTerminate(False)
    except:
        if ui: ui.messageBox('Failed:\n{}\n\nTrace:\n{}'.format('Command setup failed', traceback.format_exc()))

def stop(context):
    app = adsk.core.Application.get(); ui = app.userInterface
    try:
        cmdDef = ui.commandDefinitions.itemById('CamGeneratorV7_1')
        if cmdDef: cmdDef.deleteMe()
    except: pass

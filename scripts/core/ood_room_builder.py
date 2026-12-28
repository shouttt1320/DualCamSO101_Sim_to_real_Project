#!/usr/bin/env python3
"""
[Core Module] OOD Background Evaluation Room Builder for SO-101 Sim-to-Real
============================================================================
학습 환경(`real_wall_twin_aligned`: 밝은 아이보리 접이식 테이블·중앙 접힘선·
흰색 엠보싱 벽지·나무 몰딩·검은 상자·차가운 천장등)과 **시각적으로 완전히 다른**
결정적(Deterministic) OOD 검증 씬을 구축합니다.

기하/물리 불변 조건 (순수 시각 배경 과적합만 분리 측정):
  - 테이블 상단 높이 Z_top = 0.0 (슬랩 두께 0.030m)
  - 로봇팔 색상 (0.08, 0.33, 0.82), 양안 카메라 캘리브레이션 동일
  - 타깃 상자(/World/TargetBox) 월드 좌표 (0.130, 0.255, 0.0) 및 규격(9.6x8.3x4.4cm) 동일
  - 3cm 빨간 천 큐브(/World/RedCube) 동일 (realred1.jpg + normal)
  - 비적색 방해 소품은 모두 충돌 없는 시각 전용(no CollisionAPI / no RigidBodyAPI)
    메쉬로 작업 영역(R=0.23~0.35m, th=-45~+30도) 및 상자 외부에만 배치
"""

import json
import os
import sys

CORE_DIR = os.path.dirname(os.path.abspath(__file__))
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)

import omni.kit.commands
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

WORKSPACE_DIR = os.path.dirname(os.path.dirname(CORE_DIR))
REAL_WALL_MANIFEST = os.path.join(
    WORKSPACE_DIR, "assets", "textures", "processed", "real_wall", "real_wall_manifest.json"
)
POLYHAVEN_DIR = os.path.join(WORKSPACE_DIR, "assets", "textures", "processed", "polyhaven_pbr")


def _pbr_paths(slug: str) -> dict:
    base = os.path.join(POLYHAVEN_DIR, slug)
    return {
        "diffuse": os.path.join(base, "diffuse.jpg"),
        "normal": os.path.join(base, "normal.jpg"),
        "rough": os.path.join(base, "rough.jpg"),
    }


class OODBackgroundRoomBuilder:
    """학습 배경과 대조되는 결정적(Deterministic) OOD 시각 배경 구축 빌더."""

    def __init__(self, stage=None, cfg=None):
        self.stage = stage if stage is not None else omni.usd.get_context().get_stage()
        self.cfg = cfg or {}
        self.room_root = "/World/OODBgRoom"
        self.clutter_root = f"{self.room_root}/Clutter"
        self.manifest = self._load_manifest()
        self.lights = []

        # 테이블/벽/상자 파라미터 (m) — Z_top=0.0, 상자 위치 불변
        self.table_d = 0.78          # X: -0.10m ~ +0.68m
        self.table_w = 0.80          # Y: -0.40m ~ +0.40m
        self.table_cx = 0.29         # -0.10 + 0.39
        self.table_h = 0.225         # 바닥 Z = -0.225m
        self.wall_x = 0.56
        self.box_pos = tuple(self.cfg.get("box_pos", (0.130, 0.255, 0.0)))

    def _load_manifest(self) -> dict:
        if os.path.exists(REAL_WALL_MANIFEST):
            with open(REAL_WALL_MANIFEST, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _bind_omnipbr(
        self,
        target_prim,
        mat_path: str,
        diffuse_path: str = None,
        normal_path: str = None,
        rough_path: str = None,
        roughness: float = 0.55,
        tex_scale=(1.0, 1.0),
        diffuse_tint=None,
    ):
        """Cube/Mesh에 project_uvw Triplanar OmniPBR 바인딩."""
        mat_prim = self.stage.GetPrimAtPath(mat_path)
        if not (mat_prim and mat_prim.IsValid()):
            omni.kit.commands.execute(
                "CreateMdlMaterialPrimCommand",
                mtl_url="OmniPBR.mdl",
                mtl_name="OmniPBR",
                mtl_path=mat_path,
                select_new_prim=False,
            )
            mat_prim = self.stage.GetPrimAtPath(mat_path)

        shader = UsdShade.Shader(self.stage.GetPrimAtPath(f"{mat_path}/Shader"))
        if diffuse_path and os.path.exists(diffuse_path):
            shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(diffuse_path))
            shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
            shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(
                Gf.Vec2f(float(tex_scale[0]), float(tex_scale[1]))
            )
        if diffuse_tint is not None:
            shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_tint))
        if rough_path and os.path.exists(rough_path):
            shader.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(rough_path))
        shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
        if normal_path and os.path.exists(normal_path):
            shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(normal_path))

        UsdShade.MaterialBindingAPI.Apply(target_prim).Bind(
            UsdShade.Material(mat_prim),
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        )

    def _bind_solid_pbr(self, target_prim, mat_path: str, color_rgb, roughness: float = 0.60):
        mat = UsdShade.Material.Define(self.stage, mat_path)
        pbr = UsdShade.Shader.Define(self.stage, f"{mat_path}/PBRShader")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(target_prim).Bind(
            mat,
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        )

    def _make_cube(self, path: str, pos, scale, color=(0.5, 0.5, 0.5), rot_xyz=None):
        geom = UsdGeom.Cube.Define(self.stage, path)
        geom.GetSizeAttr().Set(1.0)
        geom.GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        prim = geom.GetPrim()
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if rot_xyz is not None:
            xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))
        return prim

    def _make_cylinder(self, path: str, pos, radius: float, height: float, axis="Z", color=(0.5, 0.5, 0.5), rot_xyz=None):
        geom = UsdGeom.Cylinder.Define(self.stage, path)
        geom.GetRadiusAttr().Set(float(radius))
        geom.GetHeightAttr().Set(float(height))
        geom.GetAxisAttr().Set(axis)
        geom.GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))
        prim = geom.GetPrim()
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if rot_xyz is not None:
            xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
        return prim

    def _hide_default_ground_planes(self):
        """기존 USD의 Z=0 기본 회색 평면을 숨겨 책상 높이(22.5cm) 및 콘크리트 바닥 노출."""
        protected_prefixes = (
            self.room_root,
            "/World/so101_dual_cam",
            "/World/RedCube",
            "/World/TargetBox",
            "/World/Table",
            "/World/Looks",
            "/World/PhysicsMaterials",
        )
        hidden = []
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        for prim in self.stage.Traverse():
            pstr = prim.GetPath().pathString
            if pstr in ("/", "/World", "/PhysicsScene") or any(pstr.startswith(pref) for pref in protected_prefixes):
                continue
            if (
                prim.IsA(UsdLux.LightAPI)
                or prim.IsA(UsdLux.DomeLight)
                or prim.IsA(UsdLux.RectLight)
                or prim.IsA(UsdLux.DistantLight)
                or prim.IsA(UsdLux.SphereLight)
                or prim.IsA(UsdPhysics.Joint)
                or "joint" in pstr.lower()
            ):
                continue
            name_l = prim.GetName().lower()
            is_named_ground = any(k in name_l for k in ("ground", "defaultground", "grid", "environment"))
            is_flat_floor = False
            if prim.IsA(UsdGeom.Plane) or prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube):
                try:
                    wb = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    sz = wb.GetSize()
                    mid_z = wb.GetMidpoint()[2]
                    if (sz[0] > 1.0 or sz[1] > 1.0) and sz[2] < 0.15 and abs(mid_z) < 0.08:
                        is_flat_floor = True
                except Exception:
                    pass
            if is_named_ground or is_flat_floor:
                try:
                    UsdGeom.Imageable(prim).MakeInvisible()
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                    hidden.append(pstr)
                except Exception:
                    pass
        if hidden:
            print(f"[OODBgRoom] Hidden default ground prims ({len(hidden)}): {hidden[:6]}")

    def _setup_walnut_table(self):
        """어두운 월넛 우드 상판 (중앙 접힘선/홈/손잡이 없음, Z_top=0.0 유지)."""
        table_prim = self.stage.GetPrimAtPath("/World/Table")
        slab_thick = 0.030
        if table_prim and table_prim.IsValid():
            xf = UsdGeom.Xformable(table_prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(self.table_cx, 0.0, -slab_thick * 0.5))
            xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            xf.AddScaleOp().Set(Gf.Vec3f(self.table_d, self.table_w, slab_thick))
            UsdGeom.Gprim(table_prim).CreateDisplayColorAttr([Gf.Vec3f(0.28, 0.18, 0.12)])
            walnut = _pbr_paths("american_walnut_veneer")
            if os.path.exists(walnut["diffuse"]):
                self._bind_omnipbr(
                    target_prim=table_prim,
                    mat_path="/World/Looks/OOD_WalnutTableMat",
                    diffuse_path=walnut["diffuse"],
                    normal_path=walnut["normal"] if os.path.exists(walnut["normal"]) else None,
                    rough_path=walnut["rough"] if os.path.exists(walnut["rough"]) else None,
                    roughness=0.52,
                    tex_scale=(1.8, 1.8),
                    diffuse_tint=(1.25, 1.08, 0.92),
                )

        ft_scope = f"{self.room_root}/WalnutTable"
        UsdGeom.Scope.Define(self.stage, ft_scope)

        # 비충돌 가죽 데스크 매트 (우측 뒤편 시각적 비대칭 부여, 0.4mm 두께)
        mat_strip = self._make_cube(
            f"{ft_scope}/LeatherDeskMat",
            pos=(0.43, -0.20, 0.0002),
            scale=(0.18, 0.24, 0.0004),
            color=(0.30, 0.19, 0.12),
        )
        leather = _pbr_paths("brown_leather")
        if os.path.exists(leather["diffuse"]):
            self._bind_omnipbr(
                target_prim=mat_strip,
                mat_path="/World/Looks/OOD_LeatherMat",
                diffuse_path=leather["diffuse"],
                normal_path=leather["normal"] if os.path.exists(leather["normal"]) else None,
                rough_path=leather["rough"] if os.path.exists(leather["rough"]) else None,
                roughness=0.68,
                tex_scale=(4.0, 4.0),
            )

        # 네 모서리 테이블 다리 (Z=-0.030 ~ -0.225)
        leg_h = self.table_h - slab_thick
        leg_cz = -slab_thick - leg_h * 0.5
        for idx, (lx, ly) in enumerate([
            (-0.04, 0.34),
            (-0.04, -0.34),
            (0.62, 0.34),
            (0.62, -0.34),
        ]):
            self._make_cylinder(
                f"{ft_scope}/Leg_{idx}",
                (lx, ly, leg_cz),
                radius=0.016,
                height=leg_h,
                color=(0.16, 0.17, 0.19),
            )

    def _setup_floor_and_walls(self):
        """페인팅 콘크리트 바닥 + 웨더드 블루 플라스터 벽 + 슬레이트 세로 패널/틸 가로 띠."""
        floor_prim = self._make_cube(
            f"{self.room_root}/RoomFloor",
            pos=(0.20, 0.0, -self.table_h - 0.010),
            scale=(3.0, 3.0, 0.020),
            color=(0.36, 0.38, 0.40),
        )
        if not floor_prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(floor_prim)
        conc = _pbr_paths("concrete_floor_painted")
        if os.path.exists(conc["diffuse"]):
            self._bind_omnipbr(
                target_prim=floor_prim,
                mat_path="/World/Looks/OOD_ConcreteFloorMat",
                diffuse_path=conc["diffuse"],
                normal_path=conc["normal"] if os.path.exists(conc["normal"]) else None,
                roughness=0.68,
                tex_scale=(2.0, 2.0),
            )

        walls_scope = f"{self.room_root}/Walls"
        UsdGeom.Scope.Define(self.stage, walls_scope)
        wall_h = 1.80
        wall_cz = -self.table_h + wall_h * 0.5

        plaster = _pbr_paths("blue_plaster_weathered")
        wall_specs = [
            ("BackWall", (self.wall_x + 0.010, 0.0, wall_cz), (0.020, 2.6, wall_h)),
            ("LeftWall", (0.20, 1.25, wall_cz), (2.6, 0.020, wall_h)),
            ("RightWall", (0.20, -1.25, wall_cz), (2.6, 0.020, wall_h)),
            ("RearWall", (-1.05, 0.0, wall_cz), (0.020, 2.6, wall_h)),
        ]
        for wname, wpos, wscale in wall_specs:
            wp = self._make_cube(f"{walls_scope}/{wname}", pos=wpos, scale=wscale, color=(0.24, 0.38, 0.48))
            if os.path.exists(plaster["diffuse"]):
                self._bind_omnipbr(
                    target_prim=wp,
                    mat_path="/World/Looks/OOD_BluePlasterMat",
                    diffuse_path=plaster["diffuse"],
                    normal_path=plaster["normal"] if os.path.exists(plaster["normal"]) else None,
                    roughness=0.80,
                    tex_scale=(1.5, 1.5),
                )

        # 학습 환경의 좌측 베이지 몰딩(Y=+0.285)과 완전히 다른 위치/색상의 다크 슬레이트 패널 2개
        for idx, py in enumerate((-0.18, 0.06)):
            strip = self._make_cube(
                f"{walls_scope}/SlatePanel_{idx}",
                pos=(self.wall_x - 0.008, py, wall_cz),
                scale=(0.016, 0.055, wall_h),
                color=(0.14, 0.17, 0.20),
            )
            self._bind_solid_pbr(strip, "/World/Looks/OOD_SlatePanelMat", (0.14, 0.17, 0.20), roughness=0.72)

        # 뒤 벽면 가로 틸(Teal) 액센트 띠 (Z=0.14m, 높이 0.12m)
        band = self._make_cube(
            f"{walls_scope}/TealAccentBand",
            pos=(self.wall_x - 0.006, 0.0, 0.14),
            scale=(0.012, 2.6, 0.12),
            color=(0.10, 0.32, 0.34),
        )
        self._bind_solid_pbr(band, "/World/Looks/OOD_TealBandMat", (0.10, 0.32, 0.34), roughness=0.65)

    def _setup_ood_target_box(self, box_prim):
        """기하 규격(9.6x8.3x4.4cm) 및 좌표(0.130, 0.255, 0.0) 동일, 외관만 틸-그린 무광으로 변경."""
        if not (box_prim and box_prim.IsValid()):
            return

        xf_root = UsdGeom.Xformable(box_prim)
        xf_root.ClearXformOpOrder()
        xf_root.AddTranslateOp().Set(Gf.Vec3d(*self.box_pos))
        xf_root.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, 0.0))

        box_path = box_prim.GetPath().pathString
        parts = [
            ("Bottom", (0.0, 0.0, 0.002), (0.096, 0.083, 0.004)),
            ("WallNorth", (0.0465, 0.0, 0.022), (0.003, 0.083, 0.044)),
            ("WallSouth", (-0.0465, 0.0, 0.022), (0.003, 0.083, 0.044)),
            ("WallEast", (0.0, -0.0400, 0.022), (0.090, 0.003, 0.044)),
            ("WallWest", (0.0, 0.0400, 0.022), (0.090, 0.003, 0.044)),
        ]
        teal_col = (0.18, 0.44, 0.36)
        for part_name, p_pos, p_scale in parts:
            part_prim = self.stage.GetPrimAtPath(f"{box_path}/{part_name}")
            if not (part_prim and part_prim.IsValid()):
                continue
            xf = UsdGeom.XformCommonAPI(part_prim)
            xf.SetTranslate(Gf.Vec3d(*p_pos))
            xf.SetScale(Gf.Vec3f(*p_scale))
            UsdGeom.Gprim(part_prim).CreateDisplayColorAttr([Gf.Vec3f(*teal_col)])
            self._bind_solid_pbr(part_prim, "/World/Looks/OOD_TealBoxMat", teal_col, roughness=0.60)

    def _setup_deterministic_clutter(self):
        """작업 영역 밖(X>0.43 또는 |Y|>0.30) 비충돌·비적색 결정적 소품 배치."""
        if not self.stage.GetPrimAtPath(self.clutter_root).IsValid():
            UsdGeom.Scope.Define(self.stage, self.clutter_root)
        else:
            parent = self.stage.GetPrimAtPath(self.clutter_root)
            for child in list(parent.GetChildren()):
                self.stage.RemovePrim(child.GetPath())

        props = [
            ("cyl", "YellowCyl", (0.455, -0.14, 0.032), (0.018, 0.064), (0.88, 0.78, 0.12), None),
            ("cube", "GreenBlock", (0.460, 0.04, 0.022), (0.055, 0.070, 0.044), (0.14, 0.56, 0.24), (0.0, 0.0, 18.0)),
            ("cube", "PurplePrism", (0.448, 0.19, 0.026), (0.048, 0.048, 0.052), (0.48, 0.22, 0.68), (0.0, 0.0, -25.0)),
            ("cube", "CyanBar", (0.485, -0.04, 0.012), (0.024, 0.140, 0.024), (0.10, 0.68, 0.76), None),
            ("cube", "MustardSlab", (0.300, -0.325, 0.010), (0.110, 0.070, 0.020), (0.82, 0.64, 0.18), (0.0, 0.0, 12.0)),
            ("cyl", "TealCyl", (0.200, -0.315, 0.028), (0.016, 0.056), (0.08, 0.55, 0.58), None),
            ("cube", "CharcoalBlock", (0.360, 0.310, 0.025), (0.075, 0.065, 0.050), (0.20, 0.22, 0.25), (0.0, 0.0, -15.0)),
        ]
        for kind, name, pos, dims, color, rot_xyz in props:
            path = f"{self.clutter_root}/{name}"
            if kind == "cyl":
                prim = self._make_cylinder(path, pos, radius=dims[0], height=dims[1], axis="Z", color=color, rot_xyz=rot_xyz)
            else:
                prim = self._make_cube(path, pos, scale=dims, color=color, rot_xyz=rot_xyz)
            self._bind_solid_pbr(prim, f"/World/Looks/OOD_Clutter_{name}", color, roughness=0.58)

    def _setup_warm_oblique_lighting(self):
        """결정적 웜 텅스텐(3300K) 사선 주광 + 약한 주변광으로 강한 방향성 그림자 형성."""
        self.lights = []
        for prim in self.stage.Traverse():
            if prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.RectLight) or prim.IsA(UsdLux.DistantLight) or prim.IsA(UsdLux.SphereLight):
                self.lights.append(prim)

        key_path = "/World/KeyRectLight"
        key_prim = self.stage.GetPrimAtPath(key_path)
        if not (key_prim and key_prim.IsValid()):
            rect_light = UsdLux.RectLight.Define(self.stage, key_path)
            key_prim = rect_light.GetPrim()
            self.lights.append(key_prim)

        for lp in self.lights:
            ia = lp.GetAttribute("inputs:intensity")
            et = lp.GetAttribute("inputs:enableColorTemperature")
            ta = lp.GetAttribute("inputs:colorTemperature")
            if lp.GetPath().pathString == key_path and lp.IsA(UsdLux.RectLight):
                w_attr = lp.GetAttribute("inputs:width")
                h_attr = lp.GetAttribute("inputs:height")
                if w_attr and w_attr.IsValid():
                    w_attr.Set(0.75)
                if h_attr and h_attr.IsValid():
                    h_attr.Set(0.55)
                lx, ly, lz = 0.40, 0.48, 1.15  # BackWall(X=0.56) 안쪽에 배치
                look_mat = Gf.Matrix4d().SetLookAt(
                    Gf.Vec3d(lx, ly, lz),
                    Gf.Vec3d(0.22, 0.0, 0.0),
                    Gf.Vec3d(0.0, 0.0, 1.0),
                ).GetInverse()
                rot_q = look_mat.ExtractRotationQuat()
                img = rot_q.GetImaginary()
                xf = UsdGeom.Xformable(lp)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(lx, ly, lz))
                xf.AddOrientOp().Set(Gf.Quatf(float(rot_q.GetReal()), float(img[0]), float(img[1]), float(img[2])))
                if ia and ia.IsValid():
                    ia.Set(4200.0)
                if et and et.IsValid():
                    et.Set(True)
                if ta and ta.IsValid():
                    ta.Set(3400.0)
            elif lp.IsA(UsdLux.DomeLight):
                if ia and ia.IsValid():
                    ia.Set(700.0)
                if et and et.IsValid():
                    et.Set(True)
                if ta and ta.IsValid():
                    ta.Set(3800.0)
            else:
                if ia and ia.IsValid():
                    ia.Set(350.0)
                if et and et.IsValid():
                    et.Set(True)
                if ta and ta.IsValid():
                    ta.Set(3500.0)

    def _setup_deterministic_red_cube(self, cube_prim_path="/World/RedCube"):
        cube_prim = self.stage.GetPrimAtPath(cube_prim_path)
        if not (cube_prim and cube_prim.IsValid()):
            return
        faces = self.manifest.get("real_red_faces", [])
        if faces and os.path.exists(faces[0].get("diffuse", "")):
            face = faces[0]
            self._bind_omnipbr(
                target_prim=cube_prim,
                mat_path="/World/Looks/OOD_RedClothMat",
                diffuse_path=face["diffuse"],
                normal_path=face.get("normal") if face.get("normal") and os.path.exists(face["normal"]) else None,
                roughness=0.85,
                tex_scale=(33.0, 33.0),
            )
        else:
            self._bind_solid_pbr(cube_prim, "/World/Looks/OOD_RedCubeMat", (0.72, 0.08, 0.08), roughness=0.85)

    def build_all(self, box_prim, cube_prim_path="/World/RedCube"):
        """결정적 OOD 배경 환경 전체 구축."""
        if not self.stage.GetPrimAtPath(self.room_root).IsValid():
            UsdGeom.Scope.Define(self.stage, self.room_root)

        self._hide_default_ground_planes()
        self._setup_walnut_table()
        self._setup_floor_and_walls()
        self._setup_ood_target_box(box_prim)
        self._setup_deterministic_clutter()
        self._setup_warm_oblique_lighting()

        from domain_randomizer import DomainRandomizer
        self._dr = DomainRandomizer(stage=self.stage)
        self._dr.set_robot_arm_3d_printed_color(color_rgb=(0.08, 0.33, 0.82), jitter=0.0)
        self._setup_deterministic_red_cube(cube_prim_path=cube_prim_path)

import { Vec2 } from "planck";

import {
    SIZE,
    WHEEL_W,
    WHEEL_R
} from "./car-dynamics.js";


export class Renderer {

    static WORLD_WIDTH = 1200;
    static WORLD_HEIGHT = 1000;

    static SCALE = 6.0;
    static PLAYFIELD = 2000 / 6.0;
    static ZOOM = 2.7;

    static GRASS = [91, 166, 91];
    static GRASS_ALT = [101, 180, 101];


    constructor({
        width = 96,
        height = 96,
        antialias = 1,
        canvas = null,
        cameraSmoothing = 0
    } = {}) {

        this.width = width;
        this.height = height;
        this.antialias = antialias;

        this.renderWidth = width * antialias;
        this.renderHeight = height * antialias;

        this.canvas = canvas
            || document.createElement("canvas");

        this.canvas.width = width;
        this.canvas.height = height;

        this.outputContext = this.canvas.getContext(
            "2d",
            { willReadFrequently: true }
        );

        this.surface = antialias > 1
            ? document.createElement("canvas")
            : this.canvas;

        this.surface.width = this.renderWidth;
        this.surface.height = this.renderHeight;

        this.ctx = this.surface.getContext("2d");

        this.sx =
            this.renderWidth / Renderer.WORLD_WIDTH;

        this.sy =
            this.renderHeight / Renderer.WORLD_HEIGHT;

        this.zoom = 1;
        this.angle = 0;
        this.cameraSmoothing = cameraSmoothing;
        this.lastCameraTime = null;
        this.lastCameraCar = null;
        this.tx = 0;
        this.ty = 0;

        this.grassGeometry = this.buildGrass();

        this.modelCanvas = document.createElement("canvas");
        this.modelCanvas.width = 64;
        this.modelCanvas.height = 64;

        this.modelContext = this.modelCanvas.getContext(
            "2d",
            { willReadFrequently: true }
        );
    }


    buildGrass() {

        const geometry = [];

        const k = Renderer.PLAYFIELD / 20;

        for (let x = -20; x < 20; x += 2) {

            for (let y = -20; y < 20; y += 2) {

                geometry.push([
                    [k * x + k, k * y],
                    [k * x, k * y],
                    [k * x, k * y + k],
                    [k * x + k, k * y + k]
                ]);
            }
        }

        return geometry;
    }


    static rgb(color) {

        return color.slice(0, 3).map(
            c => Math.max(
                0,
                Math.min(255, Math.round(c * 255))
            )
        );
    }


    static cssColor(color) {

        return `rgb(${color.join(",")})`;
    }


    updateCamera(env) {

        this.zoom =
            0.1 * Renderer.SCALE * Math.max(1 - env.t, 0)
            + Renderer.ZOOM * Renderer.SCALE
                * Math.min(env.t, 1);

        const position = env.car.hull.getPosition();

        const velocity = env.car.hull.getLinearVelocity();

        let targetAngle = -env.car.hull.getAngle();

        if (Math.hypot(velocity.x, velocity.y) > 0.5) {
            targetAngle = Math.atan2(
                velocity.x,
                velocity.y
            );
        }

        if (
            this.cameraSmoothing <= 0 ||
            this.lastCameraTime === null ||
            this.lastCameraCar !== env.car ||
            env.t < this.lastCameraTime
        ) {
            this.angle = targetAngle;
        } else {
            const delta = targetAngle - this.angle;

            const shortestDelta = Math.atan2(
                Math.sin(delta),
                Math.cos(delta)
            );

            this.angle += this.cameraSmoothing * shortestDelta;
        }

        this.lastCameraTime = env.t;
        this.lastCameraCar = env.car;

        this.cosAngle = Math.cos(this.angle);
        this.sinAngle = Math.sin(this.angle);

        this.tx = Renderer.WORLD_WIDTH / 2
            - this.zoom * (
                position.x * this.cosAngle
                - position.y * this.sinAngle
            );

        this.ty = Renderer.WORLD_HEIGHT / 4
            - this.zoom * (
                position.x * this.sinAngle
                + position.y * this.cosAngle
            );
    }


    transform(point) {

        const [x, y] = point;

        const px = this.zoom * (
            x * this.cosAngle - y * this.sinAngle
        ) + this.tx;

        const py = this.zoom * (
            x * this.sinAngle + y * this.cosAngle
        ) + this.ty;

        return [
            Math.round(px * this.sx),
            Math.round(
                (Renderer.WORLD_HEIGHT - py) * this.sy
            )
        ];
    }


    polygonVisible(points) {

        const xs = points.map(p => p[0]);
        const ys = points.map(p => p[1]);

        return !(
            Math.max(...xs) < 0
            || Math.min(...xs) >= this.renderWidth
            || Math.max(...ys) < 0
            || Math.min(...ys) >= this.renderHeight
        );
    }


    drawPolygonRGB(vertices, color) {

        const points = vertices.map(
            vertex => this.transform(vertex)
        );

        if (!this.polygonVisible(points)) return;

        this.ctx.beginPath();

        this.ctx.moveTo(
            points[0][0],
            points[0][1]
        );

        for (let i = 1; i < points.length; i++) {

            this.ctx.lineTo(
                points[i][0],
                points[i][1]
            );
        }

        this.ctx.closePath();

        this.ctx.fillStyle = Renderer.cssColor(color);
        this.ctx.fill();
    }


    drawPolygon(vertices, color) {

        this.drawPolygonRGB(
            vertices,
            Renderer.rgb(color)
        );
    }


    drawPolyline(vertices, color, linewidth = 1) {

        const points = vertices.map(
            vertex => this.transform(vertex)
        );

        if (points.length < 2) return;

        this.ctx.beginPath();

        this.ctx.moveTo(
            points[0][0],
            points[0][1]
        );

        for (let i = 1; i < points.length; i++) {

            this.ctx.lineTo(
                points[i][0],
                points[i][1]
            );
        }

        this.ctx.strokeStyle = Renderer.cssColor(
            Renderer.rgb(color)
        );

        this.ctx.lineWidth = Math.max(
            1,
            Math.round(linewidth * this.sx)
        );

        this.ctx.stroke();
    }


    drawBackground() {

        this.ctx.fillStyle = Renderer.cssColor(
            Renderer.GRASS
        );

        this.ctx.fillRect(
            0,
            0,
            this.renderWidth,
            this.renderHeight
        );

        for (const polygon of this.grassGeometry) {

            this.drawPolygonRGB(
                polygon,
                Renderer.GRASS_ALT
            );
        }
    }


    drawRoad(env) {

        for (const polygon of env.roadPoly) {

            this.drawPolygon(
                polygon.vertices,
                polygon.color
            );
        }
    }


    drawCar(car, particles = false) {

        if (particles) {

            for (const particle of car.particles) {

                this.drawPolyline(
                    particle.poly,
                    particle.color,
                    5
                );
            }
        }

        for (const body of car.drawlist) {

            for (
                let fixture = body.getFixtureList();
                fixture;
                fixture = fixture.getNext()
            ) {

                const shape = fixture.getShape();

                const vertices = shape.m_vertices.map(
                    vertex => {

                        const point = body.getWorldPoint(
                            vertex
                        );

                        return [point.x, point.y];
                    }
                );

                this.drawPolygon(
                    vertices,
                    body.color
                );
            }

            // Rotating wheel indicators.
            if (body.phase === undefined) continue;

            const a1 = body.phase;
            const a2 = body.phase + 1.2;

            const s1 = Math.sin(a1);
            const s2 = Math.sin(a2);

            let c1 = Math.cos(a1);
            let c2 = Math.cos(a2);

            if (s1 > 0 && s2 > 0) continue;

            if (s1 > 0) c1 = Math.sign(c1);
            if (s2 > 0) c2 = Math.sign(c2);

            const whitePoly = [
                [-WHEEL_W * SIZE, WHEEL_R * c1 * SIZE],
                [WHEEL_W * SIZE, WHEEL_R * c1 * SIZE],
                [WHEEL_W * SIZE, WHEEL_R * c2 * SIZE],
                [-WHEEL_W * SIZE, WHEEL_R * c2 * SIZE]
            ];

            const vertices = whitePoly.map(([x, y]) => {

                const point = body.getWorldPoint(
                    Vec2(x, y)
                );

                return [point.x, point.y];
            });

            this.drawPolygon(
                vertices,
                [0.3, 0.3, 0.3]
            );
        }
    }


    drawDashboard(env) {

        const h = Math.max(
            12,
            Math.round(this.renderHeight * 0.09)
        );

        this.ctx.fillStyle = "rgb(20,24,28)";

        this.ctx.fillRect(
            0,
            this.renderHeight - h,
            this.renderWidth,
            h
        );

        const velocity = env.car.hull.getLinearVelocity();

        const speed = Math.hypot(
            velocity.x,
            velocity.y
        );

        this.ctx.font = `${
            Math.max(10, Math.round(h * 0.65))
        }px sans-serif`;

        this.ctx.fillStyle = "rgb(240,240,240)";
        this.ctx.textBaseline = "middle";

        this.ctx.fillText(
            `Score: ${env.totalReward.toFixed(0)}`
            + `    Speed: ${speed.toFixed(1)}`,
            8 * this.antialias,
            this.renderHeight - h / 2
        );
    }


    render(env, {
        dashboard = false,
        particles = false
    } = {}) {

        this.updateCamera(env);

        this.drawBackground();
        this.drawRoad(env);
        this.drawCar(env.car, particles);

        if (dashboard) {
            this.drawDashboard(env);
        }

        if (this.antialias > 1) {

            this.outputContext.imageSmoothingEnabled = true;
            this.outputContext.imageSmoothingQuality = "high";

            this.outputContext.drawImage(
                this.surface,
                0,
                0,
                this.width,
                this.height
            );
        }

        return this.canvas;
    }


    getRGB() {

        const rgba = this.outputContext.getImageData(
            0,
            0,
            this.width,
            this.height
        ).data;

        const rgb = new Uint8Array(
            this.width * this.height * 3
        );

        for (let i = 0; i < this.width * this.height; i++) {

            rgb[i * 3] = rgba[i * 4];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }

        return rgb;
    }


    getModelInput() {

        // Resize observation from 96x96 to 64x64.
        this.modelContext.imageSmoothingEnabled = true;
        this.modelContext.imageSmoothingQuality = "low";

        this.modelContext.drawImage(
            this.canvas,
            0,
            0,
            64,
            64
        );

        const rgba = this.modelContext.getImageData(
            0,
            0,
            64,
            64
        ).data;

        const pixels = 64 * 64;

        const chw = new Float32Array(3 * pixels);

        // HWC RGBA -> CHW RGB, normalized to [0, 1].
        for (let i = 0; i < pixels; i++) {

            chw[i] = rgba[4 * i] / 255;

            chw[pixels + i] =
                rgba[4 * i + 1] / 255;

            chw[2 * pixels + i] =
                rgba[4 * i + 2] / 255;
        }

        return chw;
    }
}
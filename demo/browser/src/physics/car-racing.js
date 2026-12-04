/**
 * Adapted from OpenAI Gym 0.9.4 CarRacing-v0.
 * Original implementation by Oleg Klimov.
 * Copyright (c) 2016 OpenAI.
 * Licensed under the MIT License.
 *
 * Modified for browser-based simulation using Planck.js.
 * See licenses/GYM_LICENSE.md and THIRD_PARTY_NOTICES.md.
 */

import { World, Vec2, Polygon } from "planck";
import { Car } from "./car-dynamics.js";


export const SCALE = 6.0;
export const TRACK_RAD = 900 / SCALE;
export const PLAYFIELD = 2000 / SCALE;
export const FPS = 50;
export const ZOOM = 2.7;

export const TRACK_DETAIL_STEP = 21 / SCALE;
export const TRACK_TURN_RATE = 0.31;
export const TRACK_WIDTH = 40 / SCALE;
export const BORDER = 8 / SCALE;
export const BORDER_MIN_COUNT = 4;

export const ROAD_COLOR = [0.4, 0.4, 0.4];

const TAU = 2 * Math.PI;


function seededRandom(seed) {
    let state = seed >>> 0;

    return function () {
        state = (state + 0x6D2B79F5) >>> 0;

        let t = state;

        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);

        return ((t ^ (t >>> 14)) >>> 0)
            / 4294967296;
    };
}


function mod(i, n) {
    return ((i % n) + n) % n;
}


export class CarRacing {

    constructor(seed = 42) {

        this.seed = seed;
        this.random = seededRandom(seed);

        this.world = new World(Vec2(0, 0));

        this.road = [];
        this.roadPoly = [];
        this.track = [];
        this.car = null;

        this.reward = 0;
        this.prevReward = 0;
        this.totalReward = 0;

        this.tileVisitedCount = 0;

        this.t = 0;
        this.steps = 0;
        this.done = false;

        this.world.on("begin-contact", contact => {
            this.handleContact(contact, true);
        });

        this.world.on("end-contact", contact => {
            this.handleContact(contact, false);
        });
    }


    uniform(low, high) {
        return low + (high - low) * this.random();
    }


    handleContact(contact, begin) {

        const u1 = contact
            .getFixtureA()
            .getBody()
            .getUserData();

        const u2 = contact
            .getFixtureB()
            .getBody()
            .getUserData();

        let tile = null;
        let object = null;

        if (u1 && u1.roadFriction !== undefined) {
            tile = u1;
            object = u2;
        }

        if (u2 && u2.roadFriction !== undefined) {
            tile = u2;
            object = u1;
        }

        if (!tile) return;

        tile.color[0] = ROAD_COLOR[0];
        tile.color[1] = ROAD_COLOR[1];
        tile.color[2] = ROAD_COLOR[2];

        if (!object || !object.tiles) return;

        if (begin) {

            object.tiles.add(tile);

            if (!tile.roadVisited) {

                tile.roadVisited = true;

                this.reward += 1000 / this.track.length;

                this.tileVisitedCount++;
            }

        } else {

            object.tiles.delete(tile);
        }
    }


    createTrack() {

        const CHECKPOINTS = 12;
        const checkpoints = [];

        // Generate randomized checkpoints.
        for (let i = 0; i < CHECKPOINTS; i++) {

            let alpha =
                TAU * i / CHECKPOINTS
                + this.uniform(0, TAU / CHECKPOINTS);

            let radius = this.uniform(
                TRACK_RAD / 3,
                TRACK_RAD
            );

            if (i === 0) {
                alpha = 0;
                radius = 1.5 * TRACK_RAD;
            }

            if (i === CHECKPOINTS - 1) {

                alpha = TAU * i / CHECKPOINTS;

                this.startAlpha =
                    TAU * (-0.5) / CHECKPOINTS;

                radius = 1.5 * TRACK_RAD;
            }

            checkpoints.push([
                alpha,
                radius * Math.cos(alpha),
                radius * Math.sin(alpha)
            ]);
        }

        // Follow checkpoints to generate track geometry.
        let x = 1.5 * TRACK_RAD;
        let y = 0;
        let beta = 0;

        let destinationIndex = 0;
        let laps = 0;
        let track = [];

        let noFreeze = 2500;
        let visitedOtherSide = false;

        while (true) {

            let alpha = Math.atan2(y, x);

            if (visitedOtherSide && alpha > 0) {
                laps++;
                visitedOtherSide = false;
            }

            if (alpha < 0) {
                visitedOtherSide = true;
                alpha += TAU;
            }

            let destinationAlpha;
            let destinationX;
            let destinationY;

            while (true) {

                let failed = true;

                while (true) {

                    [
                        destinationAlpha,
                        destinationX,
                        destinationY
                    ] = checkpoints[
                        destinationIndex % checkpoints.length
                    ];

                    if (alpha <= destinationAlpha) {
                        failed = false;
                        break;
                    }

                    destinationIndex++;

                    if (
                        destinationIndex % checkpoints.length === 0
                    ) {
                        break;
                    }
                }

                if (!failed) break;

                alpha -= TAU;
            }

            const r1x = Math.cos(beta);
            const r1y = Math.sin(beta);

            const p1x = -r1y;
            const p1y = r1x;

            const dx = destinationX - x;
            const dy = destinationY - y;

            let projection = r1x * dx + r1y * dy;

            while (beta - alpha > 1.5 * Math.PI) {
                beta -= TAU;
            }

            while (beta - alpha < -1.5 * Math.PI) {
                beta += TAU;
            }

            const previousBeta = beta;

            projection *= SCALE;

            if (projection > 0.3) {
                beta -= Math.min(
                    TRACK_TURN_RATE,
                    Math.abs(0.001 * projection)
                );
            }

            if (projection < -0.3) {
                beta += Math.min(
                    TRACK_TURN_RATE,
                    Math.abs(0.001 * projection)
                );
            }

            x += p1x * TRACK_DETAIL_STEP;
            y += p1y * TRACK_DETAIL_STEP;

            track.push([
                alpha,
                0.5 * previousBeta + 0.5 * beta,
                x,
                y
            ]);

            if (laps > 4) break;

            noFreeze--;

            if (noFreeze === 0) break;
        }

        // Extract a closed loop.
        let i1 = -1;
        let i2 = -1;

        for (let i = track.length - 1; i > 0; i--) {

            const passesStart =
                track[i][0] > this.startAlpha
                && track[i - 1][0] <= this.startAlpha;

            if (passesStart && i2 === -1) {

                i2 = i;

            } else if (passesStart && i1 === -1) {

                i1 = i;
                break;
            }
        }

        if (i1 === -1 || i2 === -1) {
            return false;
        }

        track = track.slice(i1, i2 - 1);

        if (track.length < 3) return false;

        const first = track[0];
        const last = track[track.length - 1];

        const firstBeta = first[1];

        const glueDistance = Math.hypot(
            Math.cos(firstBeta) * (first[2] - last[2]),
            Math.sin(firstBeta) * (first[3] - last[3])
        );

        if (glueDistance > TRACK_DETAIL_STEP) {
            return false;
        }

        // Identify sharp turns for red-white curbs.
        const n = track.length;
        const border = new Array(n).fill(false);

        for (let i = 0; i < n; i++) {

            let good = true;
            let oneSide = 0;

            for (let neg = 0; neg < BORDER_MIN_COUNT; neg++) {

                const beta1 = track[mod(i - neg, n)][1];
                const beta2 = track[mod(i - neg - 1, n)][1];

                const difference = beta1 - beta2;

                good = good
                    && Math.abs(difference)
                    > TRACK_TURN_RATE * 0.2;

                oneSide += Math.sign(difference);
            }

            border[i] = good
                && Math.abs(oneSide) === BORDER_MIN_COUNT;
        }

        for (let i = 0; i < n; i++) {

            for (let neg = 0; neg < BORDER_MIN_COUNT; neg++) {

                const index = mod(i - neg, n);

                border[index] = border[index] || border[i];
            }
        }

        this.track = track;

        // Construct physical road tiles.
        for (let i = 0; i < n; i++) {

            const [, beta1, x1, y1] = track[i];

            const [, beta2, x2, y2] =
                track[mod(i - 1, n)];

            const road1L = [
                x1 - TRACK_WIDTH * Math.cos(beta1),
                y1 - TRACK_WIDTH * Math.sin(beta1)
            ];

            const road1R = [
                x1 + TRACK_WIDTH * Math.cos(beta1),
                y1 + TRACK_WIDTH * Math.sin(beta1)
            ];

            const road2L = [
                x2 - TRACK_WIDTH * Math.cos(beta2),
                y2 - TRACK_WIDTH * Math.sin(beta2)
            ];

            const road2R = [
                x2 + TRACK_WIDTH * Math.cos(beta2),
                y2 + TRACK_WIDTH * Math.sin(beta2)
            ];

            const vertices = [
                road1L, road1R, road2R, road2L
            ];

            const tile = this.world.createBody();

            tile.createFixture(
                Polygon(
                    vertices.map(([x, y]) => Vec2(x, y))
                ),
                { isSensor: true }
            );

            const shade = 0.01 * (i % 3);

            tile.color = ROAD_COLOR.map(
                value => value + shade
            );

            tile.roadVisited = false;
            tile.roadFriction = 1.0;

            tile.setUserData(tile);

            this.road.push(tile);

            this.roadPoly.push({
                vertices,
                color: tile.color
            });

            // Add visual curbs.
            if (border[i]) {

                const side = Math.sign(beta2 - beta1);

                const b1L = [
                    x1 + side * TRACK_WIDTH * Math.cos(beta1),
                    y1 + side * TRACK_WIDTH * Math.sin(beta1)
                ];

                const b1R = [
                    x1 + side * (TRACK_WIDTH + BORDER)
                        * Math.cos(beta1),
                    y1 + side * (TRACK_WIDTH + BORDER)
                        * Math.sin(beta1)
                ];

                const b2L = [
                    x2 + side * TRACK_WIDTH * Math.cos(beta2),
                    y2 + side * TRACK_WIDTH * Math.sin(beta2)
                ];

                const b2R = [
                    x2 + side * (TRACK_WIDTH + BORDER)
                        * Math.cos(beta2),
                    y2 + side * (TRACK_WIDTH + BORDER)
                        * Math.sin(beta2)
                ];

                this.roadPoly.push({
                    vertices: [b1L, b1R, b2R, b2L],
                    color: i % 2 === 0
                        ? [1, 1, 1]
                        : [1, 0, 0]
                });
            }
        }

        return true;
    }


    reset(seed = this.seed) {

        this.destroy();

        this.seed = seed;
        this.random = seededRandom(seed);

        this.reward = 0;
        this.prevReward = 0;
        this.totalReward = 0;

        this.tileVisitedCount = 0;

        this.t = 0;
        this.steps = 0;
        this.done = false;

        let success = false;

        for (let attempt = 0; attempt < 100; attempt++) {

            if (this.createTrack()) {
                success = true;
                break;
            }
        }

        if (!success) {
            throw new Error("Track generation failed.");
        }

        const [, beta, x, y] = this.track[0];

        this.car = new Car(
            this.world,
            beta,
            x,
            y
        );

        // Initial physics step, without an action.
        return this.step(null);
    }


    step(action) {

        if (this.done) {
            throw new Error("Episode finished. Reset first.");
        }

        if (action !== null) {

            this.car.steer(-action[0]);
            this.car.gas(action[1]);
            this.car.brake(action[2]);
        }

        this.car.step(1 / FPS);

        this.world.step(
            1 / FPS,
            180,
            60
        );

        this.t += 1 / FPS;

        let stepReward = 0;

        if (action !== null) {

            this.steps++;

            this.reward -= 0.1;

            this.car.fuelSpent = 0;

            stepReward = this.reward - this.prevReward;

            this.prevReward = this.reward;

            if (this.tileVisitedCount === this.track.length) {
                this.done = true;
            }

            const position = this.car.hull.getPosition();

            if (
                Math.abs(position.x) > PLAYFIELD
                || Math.abs(position.y) > PLAYFIELD
            ) {
                this.done = true;
                stepReward = -100;
            }

            this.totalReward += stepReward;
        }

        return {
            reward: stepReward,
            totalReward: this.totalReward,
            terminated: this.done,
            truncated: false,
            steps: this.steps,
            tilesVisited: this.tileVisitedCount,
            totalTiles: this.track.length
        };
    }


    destroy() {

        if (this.car) {
            this.car.destroy();
            this.car = null;
        }

        for (const tile of this.road) {
            this.world.destroyBody(tile);
        }

        this.road = [];
        this.roadPoly = [];
        this.track = [];
    }


    close() {
        this.destroy();
    }
}
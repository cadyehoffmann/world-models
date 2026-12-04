/**
 * Adapted from OpenAI Gym 0.9.4 CarRacing-v0.
 * Original implementation by Oleg Klimov.
 * Copyright (c) 2016 OpenAI.
 * Licensed under the MIT License.
 *
 * Modified for browser-based simulation using Planck.js.
 * See licenses/GYM_LICENSE.md and THIRD_PARTY_NOTICES.md.
 */

import {
    Vec2,
    Polygon,
    RevoluteJoint
} from "planck";


export const SIZE = 0.02;

export const ENGINE_POWER = 100000000 * SIZE ** 2;
export const WHEEL_MOMENT_OF_INERTIA = 4000 * SIZE ** 2;
export const FRICTION_LIMIT = 1000000 * SIZE ** 2;

export const WHEEL_R = 27;
export const WHEEL_W = 14;

export const WHEELPOS = [
    [-55, 80],
    [55, 80],
    [-55, -82],
    [55, -82]
];

export const HULL_POLYS = [
    [
        [-60, 130], [60, 130],
        [60, 110], [-60, 110]
    ],
    [
        [-15, 120], [15, 120],
        [20, 20], [-20, 20]
    ],
    [
        [25, 20], [50, -10],
        [50, -40], [20, -90],
        [-20, -90], [-50, -40],
        [-50, -10], [-25, 20]
    ],
    [
        [-50, -120], [50, -120],
        [50, -90], [-50, -90]
    ]
];

export const WHEEL_POLY = [
    [-WHEEL_W, WHEEL_R],
    [WHEEL_W, WHEEL_R],
    [WHEEL_W, -WHEEL_R],
    [-WHEEL_W, -WHEEL_R]
];


function scaledPolygon(vertices) {
    return Polygon(
        vertices.map(([x, y]) =>
            Vec2(x * SIZE, y * SIZE)
        )
    );
}


export class Car {

    constructor(world, initAngle, initX, initY) {

        this.world = world;

        this.hull = world.createDynamicBody({
            position: Vec2(initX, initY),
            angle: initAngle
        });

        for (const vertices of HULL_POLYS) {
            this.hull.createFixture(
                scaledPolygon(vertices),
                { density: 1.0 }
            );
        }

        this.hull.color = [0.8, 0, 0];

        this.wheels = [];
        this.particles = [];
        this.fuelSpent = 0;

        for (const [wx, wy] of WHEELPOS) {

            const wheel = world.createDynamicBody({
                position: Vec2(
                    initX + wx * SIZE,
                    initY + wy * SIZE
                ),
                angle: initAngle
            });

            wheel.createFixture(
                scaledPolygon(WHEEL_POLY),
                {
                    density: 0.1,
                    filterCategoryBits: 0x0020,
                    filterMaskBits: 0x0001,
                    restitution: 0
                }
            );

            wheel.wheelRad = WHEEL_R * SIZE;
            wheel.color = [0, 0, 0];

            wheel.gas = 0;
            wheel.brake = 0;
            wheel.steer = 0;
            wheel.phase = 0;
            wheel.omega = 0;

            wheel.skidStart = null;
            wheel.skidParticle = null;

            wheel.tiles = new Set();

            wheel.setUserData(wheel);

            wheel.joint = world.createJoint(
                RevoluteJoint({
                    bodyA: this.hull,
                    bodyB: wheel,

                    localAnchorA: Vec2(
                        wx * SIZE,
                        wy * SIZE
                    ),

                    localAnchorB: Vec2(0, 0),

                    referenceAngle: 0,

                    enableMotor: true,
                    enableLimit: true,

                    maxMotorTorque:
                        180 * 900 * SIZE ** 2,

                    motorSpeed: 0,
                    lowerAngle: -0.4,
                    upperAngle: 0.4
                })
            );

            this.wheels.push(wheel);
        }

        this.drawlist = [
            ...this.wheels,
            this.hull
        ];
    }


    gas(value) {

        value = Math.max(0, Math.min(1, value));

        // Rear-wheel drive.
        for (const wheel of this.wheels.slice(2, 4)) {

            const difference = value - wheel.gas;

            wheel.gas += Math.min(difference, 0.1);
        }
    }


    brake(value) {

        for (const wheel of this.wheels) {
            wheel.brake = value;
        }
    }


    steer(value) {

        this.wheels[0].steer = value;
        this.wheels[1].steer = value;
    }


    step(dt) {

        for (const wheel of this.wheels) {

            // Steering motor.
            const difference =
                wheel.steer - wheel.joint.getJointAngle();

            wheel.joint.setMotorSpeed(
                Math.sign(difference)
                * Math.min(50 * Math.abs(difference), 3)
            );

            // Road versus grass friction.
            let grass = true;
            let frictionLimit = FRICTION_LIMIT * 0.6;

            for (const tile of wheel.tiles) {

                frictionLimit = Math.max(
                    frictionLimit,
                    FRICTION_LIMIT * tile.roadFriction
                );

                grass = false;
            }

            // Forward and lateral wheel velocities.
            const forward = wheel.getWorldVector(
                Vec2(0, 1)
            );

            const side = wheel.getWorldVector(
                Vec2(1, 0)
            );

            const velocity = wheel.getLinearVelocity();

            const vf =
                forward.x * velocity.x
                + forward.y * velocity.y;

            const vs =
                side.x * velocity.x
                + side.y * velocity.y;

            // Engine power and angular acceleration.
            wheel.omega +=
                dt * ENGINE_POWER * wheel.gas
                / WHEEL_MOMENT_OF_INERTIA
                / (Math.abs(wheel.omega) + 5);

            this.fuelSpent +=
                dt * ENGINE_POWER * wheel.gas;

            // Braking.
            if (wheel.brake >= 0.9) {

                wheel.omega = 0;

            } else if (wheel.brake > 0) {

                const direction = -Math.sign(wheel.omega);

                const magnitude = Math.min(
                    15 * wheel.brake,
                    Math.abs(wheel.omega)
                );

                wheel.omega += direction * magnitude;
            }

            wheel.phase += wheel.omega * dt;

            // Tire forces.
            const vr = wheel.omega * wheel.wheelRad;

            let fForce = -vf + vr;
            let pForce = -vs;

            fForce *= 205000 * SIZE ** 2;
            pForce *= 205000 * SIZE ** 2;

            const force = Math.hypot(fForce, pForce);

            // Skid particles.
            this.updateSkid(
                wheel,
                force,
                frictionLimit,
                grass
            );

            // Friction limit.
            if (force > frictionLimit) {

                fForce *= frictionLimit / force;
                pForce *= frictionLimit / force;
            }

            // Wheel rotation feedback.
            wheel.omega -=
                dt * fForce * wheel.wheelRad
                / WHEEL_MOMENT_OF_INERTIA;

            // Apply physical forces.
            wheel.applyForceToCenter(
                Vec2(
                    pForce * side.x + fForce * forward.x,
                    pForce * side.y + fForce * forward.y
                ),
                true
            );
        }
    }


    updateSkid(wheel, force, frictionLimit, grass) {

        const position = wheel.getPosition();
        const point = [position.x, position.y];

        if (force > 2 * frictionLimit) {

            const particle = wheel.skidParticle;

            if (
                particle
                && particle.grass === grass
                && particle.poly.length < 30
            ) {

                particle.poly.push(point);

            } else if (wheel.skidStart === null) {

                wheel.skidStart = point;

            } else {

                wheel.skidParticle = this.createParticle(
                    wheel.skidStart,
                    point,
                    grass
                );

                wheel.skidStart = null;
            }

        } else {

            wheel.skidStart = null;
            wheel.skidParticle = null;
        }
    }


    createParticle(point1, point2, grass) {

        const particle = {
            color: grass ? [0.4, 0.4, 0] : [0, 0, 0],
            ttl: 1,
            poly: [point1, point2],
            grass
        };

        this.particles.push(particle);

        while (this.particles.length > 30) {
            this.particles.shift();
        }

        return particle;
    }


    destroy() {

        this.world.destroyBody(this.hull);

        for (const wheel of this.wheels) {
            this.world.destroyBody(wheel);
        }

        this.hull = null;
        this.wheels = [];
        this.drawlist = [];
        this.particles = [];
    }
}
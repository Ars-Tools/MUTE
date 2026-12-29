// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.
import PackageDescription
let package = Package(
    name: "MUTE",
	platforms: [
        .iOS(.v27),
		.tvOS(.v27),
		.macCatalyst(.v27),
		.macOS(.v27)
	],
    products: [
        .library(
            name: "MUTE.ASP",
            targets: ["ASP"]
		),.library(
            name: "MUTE.BSP",
            targets: ["BSP"]
        ),
        .library(
            name: "MUTE.DSP",
            targets: ["DSP"]
        ),
        .library(
            name: "MUTE.ESP",
            targets: ["ESP"]
        ),
        .library(
            name: "MUTE.FSP",
            targets: ["FSP"]
        ),
        .library(
            name: "MUTE.HSP",
            targets: ["HSP"]
        ),
        .library(
            name: "MUTE.ISP",
            targets: ["ISP"]
        ),
        .library(
            name: "MUTE.KSP",
            targets: ["KSP"]
        ),
        .library(
            name: "MUTE.MSP",
            targets: ["MSP"]
        ),
        .library(
            name: "MUTE.PSP",
            targets: ["PSP"]
        ),
        .library(
            name: "MUTE.WSP",
            targets: ["WSP"]
        )
    ],
	dependencies: [
		.package(url: "https://github.com/ars-tools/muce", branch: "release"),
        .package(url: "https://github.com/ars-tools/muse", branch: "experimental"),
    ],
    targets: [
		.target(
			name: "ASP",
			dependencies: [
				"DSP",
				"WSP",
				.product(name: "MUCE.Signal", package: "MUCE"),
			],
			path: "ASP/Sources",
			cSettings: [
				.define("ACCELERATE_NEW_LAPACK"),
				.define("ACCELERATE_LAPACK_ILP64")
			],
			linkerSettings: [
				.linkedFramework("AVFoundation"),
				.linkedFramework("AudioToolbox"),
				.linkedFramework("CoreMIDI"),
			]
		),
		.testTarget(
			name: "ASPTests",
            dependencies: ["ASP", "BSP", "FSP", .product(name: "MUCE.Signal", package: "MUCE")],
			path: "ASP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
		),
        .target(
            name: "BSP",
            dependencies: [
                "DSP",
                "ESP",
                .product(name: "MUCE.Signal", package: "MUCE"),
            ],
            path: "BSP/Sources",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
        .testTarget(
            name: "BSPTests",
            dependencies: ["BSP"],
            path: "BSP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
//        .target(
//            name: "CSP",
//            path: "KSP/Sources",
//            publicHeadersPath: ".",
//            cSettings: [
//                .define("ACCELERATE_NEW_LAPACK"),
//                .define("ACCELERATE_LAPACK_ILP64")
//            ]
//        ),
//        .testTarget(
//            name: "CSPTests",
//            dependencies: ["CSP"],
//            path: "KSP/Tests",
//            cSettings: [
//                .define("ACCELERATE_NEW_LAPACK"),
//                .define("ACCELERATE_LAPACK_ILP64")
//            ]
//        ),
		.target(
			name: "DSP",
			dependencies: [
                "KSP",
                "ESP",
				.product(name: "MUSE.Primitives", package: "MUSE"),
				.product(name: "MUSE.Essentials", package: "MUSE"),
				.product(name: "MUCE.Auxiliary", package: "MUCE"),
				.product(name: "MUCE.Chrono", package: "MUCE"),
				.product(name: "MUCE.Signal", package: "MUCE"),
			],
			path: "DSP/Sources",
			cSettings: [
				.define("ACCELERATE_NEW_LAPACK"),
				.define("ACCELERATE_LAPACK_ILP64")
			],
		),
        .testTarget(
            name: "DSPTests",
            dependencies: ["DSP", .product(name: "MUCE.Signal", package: "MUCE")],
            path: "DSP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
        .target(
            name: "ESP",
            dependencies: [
                .product(name: "MUSE.Primitives", package: "MUSE"),
                .product(name: "MUSE.Essentials", package: "MUSE"),
                .product(name: "MUSE.Algorithms", package: "MUSE"),
                .product(name: "MUCE.Signal", package: "MUCE"),
                "KSP",
            ],
            path: "ESP/Sources",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
        .testTarget(
            name: "ESPTests",
            dependencies: [
                "ESP",
                .product(name: "MUSE.Algorithms", package: "MUSE"),
            ],
            path: "ESP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
		.target(
			name: "KSP",
            dependencies: [
                .product(name: "MUSE.Essentials", package: "MUSE"),
            ],
			path: "KSP/Sources",
			publicHeadersPath: ".",
			cSettings: [
				.define("ACCELERATE_NEW_LAPACK"),
				.define("ACCELERATE_LAPACK_ILP64")
			]
		),
		.testTarget(
			name: "KSPTests",
			dependencies: [
				"KSP",
				.product(name: "MUSE.Primitives", package: "MUSE"),
			],
			path: "KSP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ],
		),
		.target(
			name: "FSP",
			dependencies: [
                "DSP", 
                "ESP",
                "KSP",
                .product(name: "MUSE.Algorithms", package: "MUSE"),
                .product(name: "MUCE.Signal", package: "MUCE"),
            ],
			path: "FSP/Sources",
			cSettings: [
				.define("ACCELERATE_NEW_LAPACK"),
				.define("ACCELERATE_LAPACK_ILP64")
			]
		),
		.testTarget(
			name: "FSPTests",
			dependencies: [
				"FSP",
				.product(name: "MUSE.Primitives", package: "MUSE"),
				.product(name: "MUCE.Auxiliary", package: "MUCE"),
			],
			path: "FSP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
		),
        .target(
            name: "HSP",
            dependencies: [
                .product(name: "MUCE.Auxiliary", package: "MUCE"),
            ],
            path: "HSP/Sources",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
        .target(
            name: "ISP",
            dependencies: ["DSP", "ESP", "FSP"],
            path: "ISP/Sources",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
        .testTarget(
            name: "ISPTests",
            dependencies: [
                "ISP",
                "ESP",
                "KSP",
            ],
            path: "ISP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
		// Musical Symbol Processing
        .target(
            name: "MSP",
            dependencies: [
                .product(name: "MUSE.Primitives", package: "MUSE"),
            ],
            path: "MSP/Sources",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
        .testTarget(
            name: "MSPTests",
            dependencies: [
                "MSP",
                .product(name: "MUSE.Primitives", package: "MUSE"),
            ],
            path: "MSP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
		// Symbolic OPS
		.target(
			name: "WSP",
			dependencies: [
				.product(name: "MUCE.Signal", package: "MUCE"),
			],
			path: "WSP/Sources",
			linkerSettings: [
				.linkedFramework("CoreMIDI"),
			]
		),
		.testTarget(
			name: "WSPTests",
			dependencies: ["WSP"],
			path: "WSP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
		),
        //
        .target(
            name: "PSP",
            dependencies: [
                "DSP",
                "ESP",
                "FSP",
                "KSP",
                .product(name: "MUSE.Primitives", package: "MUSE"),
                .product(name: "MUSE.Essentials", package: "MUSE"),
                .product(name: "MUSE.Algorithms", package: "MUSE"),
                .product(name: "MUSE.Special", package: "MUSE"),
                .product(name: "MUCE.Auxiliary", package: "MUCE"),
            ],
            path: "PSP/Sources",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        ),
        .testTarget(
            name: "PSPTests",
            dependencies: [
                "PSP",
                .product(name: "MUSE.Primitives", package: "MUSE"),
                .product(name: "MUSE.Algorithms", package: "MUSE"),
                .product(name: "MUSE.Special", package: "MUSE"),
            ],
            path: "PSP/Tests",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .define("ACCELERATE_LAPACK_ILP64")
            ]
        )
    ]
)

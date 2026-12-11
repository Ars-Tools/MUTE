//
//  App.swift
//  MUTE
//
//  Created by Kota on 12/2/25.
//
import SwiftUI
import GSP

@main
struct App: SwiftUI.App {
    @State private var doc = Bezier.Doc.sample

    var body: some Scene {
        WindowGroup {
            Bezier.Pad($doc)
        }
    }
}

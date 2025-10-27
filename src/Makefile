# CS5330 Project 2 - Real-time 2D Object Recognition
# Makefile

CXX = g++
CXXFLAGS = -std=c++14 -Wall -I../include
LDFLAGS = `pkg-config --cflags --libs opencv4`
BINDIR = ../bin

all: objRecognition

objRecognition:
	$(CXX) $(CXXFLAGS) objRecognition.cpp -o $(BINDIR)/objRecognition $(LDFLAGS)

clean:
	rm -f $(BINDIR)/*

.PHONY: all clean
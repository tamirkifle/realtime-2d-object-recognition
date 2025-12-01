# Real-time 2D Object Recognition - Build Configuration
# Makefile

CXX = g++
CXXFLAGS = -std=c++14 -Wall -I../include
LDFLAGS = `pkg-config --cflags --libs opencv4`
BINDIR = ../bin

all: objRecognition

objRecognition: objRecognition.cpp application_controller.cpp video_processor.cpp threshold.cpp morphology.cpp segmentation.cpp features.cpp database.cpp database_gui.cpp recognition.cpp evaluation.cpp confusion_matrix_gui.cpp utilities.cpp eigenspace.cpp gui.cpp batch.cpp batch_utils.cpp batch_training.cpp batch_testing.cpp embedding_viz.cpp
	$(CXX) $(CXXFLAGS) objRecognition.cpp application_controller.cpp video_processor.cpp threshold.cpp morphology.cpp segmentation.cpp features.cpp database.cpp database_gui.cpp recognition.cpp evaluation.cpp confusion_matrix_gui.cpp utilities.cpp eigenspace.cpp gui.cpp batch.cpp batch_utils.cpp batch_training.cpp batch_testing.cpp embedding_viz.cpp -o $(BINDIR)/objRecognition $(LDFLAGS)

clean:
	rm -f $(BINDIR)/*

.PHONY: all clean
CXX ?= g++
CXXFLAGS = -std=c++17 -O1 -Wall -Wextra -Wno-unused-parameter
SRC = ../xiao/myolight_xiao/src
CORE = $(SRC)/emgfilt.cpp $(SRC)/gesture.cpp $(SRC)/twist.cpp $(SRC)/feats.cpp

all: run_tests replay

run_tests: run_tests.cpp synth.h $(CORE) $(SRC)/*.h ../pico/gamma.h
	$(CXX) $(CXXFLAGS) -o $@ run_tests.cpp $(CORE) -lm

replay: replay.cpp $(CORE) $(SRC)/*.h
	$(CXX) $(CXXFLAGS) -o $@ replay.cpp $(CORE) -lm

test: run_tests
	./run_tests
	python3 check_uuids.py

clean:
	rm -f run_tests replay

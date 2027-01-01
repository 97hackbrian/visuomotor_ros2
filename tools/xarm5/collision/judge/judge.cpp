// Distance between the parts of the arm with FCL, the collision library of MoveIt: triangle against triangle, on the meshes themselves. It knows nothing of self_collision.py. See judge.py.
//   judge meshes.bin postures.bin distances.bin
// meshes.bin: [n parts] and for each: [nv][nt][3 nv doubles][3 nt int32]; postures.bin: [np pairs][pairs as 2 int32][m][for each posture and pair, 12 doubles: pose of the second part in the frame of the first]
#include <fcl/fcl.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

using Model = fcl::BVHModel<fcl::OBBRSSd>;

template <class T> T get(std::ifstream& f) { T v; f.read(reinterpret_cast<char*>(&v), sizeof(T)); return v; }

int main(int argc, char** argv) {
  if (argc < 4) return 1;
  std::ifstream f(argv[1], std::ios::binary), g(argv[2], std::ios::binary);
  std::vector<std::shared_ptr<Model>> parts(get<int32_t>(f));
  for (auto& m : parts) {
    const int nv = get<int32_t>(f), nt = get<int32_t>(f);
    std::vector<fcl::Vector3d> v(nv);
    std::vector<fcl::Triangle> t(nt);
    for (auto& p : v) for (int k = 0; k < 3; ++k) p[k] = get<double>(f);
    for (auto& s : t) { const int a = get<int32_t>(f), b = get<int32_t>(f), c = get<int32_t>(f); s.set(a, b, c); }
    m = std::make_shared<Model>();
    m->beginModel(); m->addSubModel(v, t); m->endModel();
  }
  std::vector<std::pair<int, int>> pairs(get<int32_t>(g));
  for (auto& p : pairs) { p.first = get<int32_t>(g); p.second = get<int32_t>(g); }
  const int m = get<int32_t>(g), n = pairs.size();
  std::vector<double> poses(size_t(m) * n * 12), out(size_t(m) * n);
  g.read(reinterpret_cast<char*>(poses.data()), poses.size() * sizeof(double));
  std::vector<std::thread> pool;
  const int jobs = std::max(1u, std::thread::hardware_concurrency() / 2);
  for (int j = 0; j < jobs; ++j) pool.emplace_back([&, j] {
    for (size_t i = j; i < out.size(); i += jobs) {
      const double* p = &poses[12 * i];
      fcl::Transform3d X = fcl::Transform3d::Identity();
      for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) X.linear()(r, c) = p[4 * r + c]; X.translation()[r] = p[4 * r + 3]; }
      const auto& q = pairs[i % n];
      fcl::CollisionRequestd cq; fcl::CollisionResultd cr;
      const auto I = fcl::Transform3d::Identity();
      if (fcl::collide(parts[q.first].get(), I, parts[q.second].get(), X, cq, cr)) { out[i] = -1.0; continue; }   // their triangles cross
      fcl::DistanceRequestd dq; fcl::DistanceResultd dr;
      out[i] = fcl::distance(parts[q.first].get(), I, parts[q.second].get(), X, dq, dr);
    }
  });
  for (auto& t : pool) t.join();
  std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<char*>(out.data()), out.size() * sizeof(double));
}
